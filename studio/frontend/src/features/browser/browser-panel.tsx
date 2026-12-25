// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { shouldUseCustomWindowTitlebar } from "@/components/tauri/window-titlebar";
import { ATTACHMENT_PAGE_SCALES } from "@/components/assistant-ui/attachment-viewer-meta";
import { ScaleMenu } from "@/components/media-viewer";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Popover, PopoverAnchor, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuShortcut,
  ContextMenuTrigger,
} from "@/components/ui/context-menu";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuShortcut,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Spinner } from "@/components/ui/spinner";
import { AgentBar } from "./agent/agent-bar";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { ShortcutKbd } from "@/components/ui/shortcut-kbd";
import {
  ATTACHMENT_KIND_ICONS,
  ATTACHMENT_KIND_ICON_CLASS,
  attachmentFileKind,
  useChatRuntimeStore,
  withProjectPlace,
} from "@/features/chat";
import { sandboxHtmlOrigins } from "@/components/assistant-ui/sandbox-html-images";
import { startLibraryChat } from "@/features/library";
import { libraryFileType } from "@/features/library/file-name";
import {
  useSettingsDialogStore,
  useShortcut,
  useShortcutLabel,
} from "@/features/settings";
import { FIND_SKIP_ATTRIBUTE, requestFind } from "@/features/find-in-page";
import { registerZoomScope } from "@/features/interface-zoom";
import { useCopyFeedback } from "@/hooks/use-copy-feedback";
import { useLocale, useT } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { ChevronDownStandardIcon, ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { asPng, copyToClipboard, copyToClipboardFrom } from "@/lib/copy-to-clipboard";
import { openExternalLink } from "@/lib/open-link";
import {
  LineWrapDisableIcon,
  LineWrapIcon,
  Settings01Icon,
  SiteInfoIcon,
  TrashIcon,
} from "@/lib/hugeicons-derived";
import { ShieldAlertGlyph } from "@/lib/shield-alert-icon";
import { SquareDashedMousePointerIcon } from "@/lib/annotate-icon";
import { Tick02Icon } from "@/lib/tick-icon";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  CodeXmlIcon,
  GitCompareIcon,
  Refresh01Icon,
  Search01Icon,
  ArrowUpRight01Icon,
  BubbleChatAddIcon,
  Cancel01Icon,
  Clock01Icon,
  ComputerTerminal01Icon,
  Link01Icon,
  Download01Icon,
  InternetIcon,
  MinusSignIcon,
  MoreHorizontalIcon,
  LayoutAlignLeftIcon,
  LayoutAlignRightIcon,
  PanelLeftIcon,
  PanelRightIcon,
  PictureInPictureOnIcon,
  PlusSignIcon,
  SmartPhone01Icon,
  StarIcon,
  TextAlignLeft01Icon,
  Tablet01Icon,
  ThreeDViewIcon,
  UndoIcon,
  ViewIcon,
  VolumeMute02Icon,
} from "@hugeicons/core-free-icons";
import { Folder01Icon } from "@/lib/folder-icons";
import { Copy01Icon } from "@/lib/copy-icon";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { ArrowLeft, ArrowRight } from "lucide-react";
import { useNavigate } from "@tanstack/react-router";
import {
  type PointerEvent as ReactPointerEvent,
  type ReactElement,
  type ReactNode,
  type RefObject,
  createContext,
  memo,
  useContext,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import { displayAddress, fileNameFromUrl, hostOf, isLoopbackUrl, isPrivateLanUrl, resolveAddress } from "./address";
import { OtherSurfaceError, canPrintFrames, printPage, screenshotPage } from "./capture";
import { canScreenshot } from "./screenshot-support";
import { stageEditsPrompt } from "./stage-edits";
import { revealLabelKey } from "./download-format";
import { isDangerousDownload } from "./download-safety";
import { type BrowserDownload, saveBrowserDownload, saveNeedsClick, savePage, saveShownFile } from "./downloads";
import {
  type OpenWithApp,
  localCopyPath,
  openLocalCopy,
  openWithApps,
  revealLocalCopy,
  withLocalCopy,
} from "./open-with";
import { DownloadsButton } from "./downloads-button";
import { BROWSER_FIND_TARGET, registerBrowserFind } from "./find";
import { ClearBrowsingDataDialog } from "./clear-data-dialog";
import { SiteFavicon } from "./site-favicon";
import { useBrowserHistoryStore } from "./history-store";
import { AnnotateLayer, WebAnnotateLayer } from "./annotate-layer";
import { markCount, useAnnotateMarks } from "./annotate-marks";
import { type AddressSuggestion, addressSuggestions, splitMatches, untypedSuggestions } from "./address-suggestions";
import { BookmarkStar, BookmarksBar } from "./bookmarks";
import { useBookmarkFor, useBrowserBookmarksStore } from "./bookmarks-store";
import { browserTabType, fileBarKind, mediaKind } from "./file-kind";
import { canCopyVideoFrame, copyVideoFrame, tabVideo } from "./video-registry";
import { CONTEXT_MENU } from "./link-context-menu";
import { RunningDot, SurfaceContextItem } from "./surface-tab";
import { FLOATING_SCALE_VAR } from "./floating-events";
import { announceGrab, lastPressDragged, nudgeFloating, startFloatingGesture } from "./floating-preview";
import { CONTEXT_TAB_MENU, TabMenuItems, focusRenameField, renameTabTo, setTabMuted } from "./tab-menu";
import {
  CertificateIcon,
  EnterFullViewIcon,
  ExitFullViewIcon,
  PadlockIcon,
  PadlockOpenIcon,
} from "./icons";
import { isEditorPreviewTab, threadOfChatKey } from "./editor-preview-tab";
import {
  hasNativeView,
  nativeAction,
  nativePageHasKeys,
  returnToNativePage,
  startNativeViews,
  useNativeBrowser,
} from "./native-view";
import { grantLocalOrigin, localOriginGranted, reopenClosedTab } from "./native-support";
import { type BookmarksToolbarMode, useBrowserPrefsStore } from "./prefs-store";
import {
  type BrowserEntry,
  type BrowserTab,
  DEFAULT_FILE_VIEW,
  MAX_TAB_TITLE_CHARS,
  type DeviceMode,
  type FileViewMode,
  type FileViewState,
  browserFile,
  cachedPage,
  chatTabs,
  currentEntry,
  isWebStart,
  entryKey,
  pageDownload,
  tabOnlyEdits,
  useBrowserStore,
} from "./store";
import { requestFrameSnapshot, sendFrameCommand, useFrameAvailable } from "./page-frame";
import { type SurfaceId, useSurfaceViews } from "./surfaces";
import { NewTabSearchContext } from "./new-tab-search";
import { TabView } from "./tab-view";
import { ZOOM_STEPS, canZoom, homeZoom, stepZoom, zoomTab } from "./zoom";
import { useShallow } from "zustand/shallow";

function tabAddress(tab: BrowserTab | undefined): string {
  if (!tab) return "";
  const entry = currentEntry(tab);
  if (entry.kind === "web") return tab.displayUrl ?? entry.url;
  if (entry.kind === "file") return entry.name;
  return "";
}

/** "invoice_INV-6-1.pdf" -> "Invoice Inv 6 1", as the file button shows it. */
export function fileTitle(name: string): string {
  const base = name
    .replace(/\.[^./]{1,8}$/, "")
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return (base || name).replace(
    /\S+/g,
    (word) => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase(),
  );
}

// Borderless: the floating toolbar shadow (index.css) separates it. Dark values live in
// variables so dark: cannot outrank hover.
const PILL_SURFACE = "bg-(--pill-bg) [--pill-bg:var(--card)] dark:[--pill-bg:var(--accent)]";
// Hover and press shade the pill: darker in light mode, lighter in dark.
const PILL = cn(
  PILL_SURFACE,
  "[--pill-hover:8%] [--pill-press:12%] dark:[--pill-hover:7%] dark:[--pill-press:12%]",
  "transition-colors disabled:pointer-events-none",
  "hover:bg-[color-mix(in_oklab,var(--pill-bg),var(--foreground)_var(--pill-hover))]",
  "data-[state=open]:bg-[color-mix(in_oklab,var(--pill-bg),var(--foreground)_var(--pill-hover))]",
  "active:bg-[color-mix(in_oklab,var(--pill-bg),var(--foreground)_var(--pill-press))]",
);

const TOOLBAR_BUTTON =
  "size-8 text-foreground disabled:hover:text-foreground disabled:opacity-30";

/** IconButton's own look, for toolbar buttons rendered elsewhere (DownloadsButton). */
const TOOLBAR_ICON_BUTTON =
  "flex size-7 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default disabled:opacity-35 disabled:hover:bg-transparent disabled:hover:text-muted-foreground";
const NAV_BUTTON =
  "size-7 rounded-full text-foreground disabled:hover:text-foreground disabled:opacity-30";
const NAV_ICON = "size-4";
const ANNOTATE_BUTTON = "size-7 shrink-0 rounded-full p-0 text-foreground";
// Half a pixel right and down: the frame's whole top-left corner and the pointer aimed back at it
// read as up and left of centre, though the strokes are centred.
// Under the row's 16px: its dashed square fills the box, so at full size it reads larger.
const ANNOTATE_GLYPH = "size-[calc(var(--spacing)*3.84)] translate-x-[0.5px] translate-y-[0.5px]";
const NAV_STROKE = 2;
const URLBAR =
  "bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] focus-within:bg-[color-mix(in_oklab,var(--foreground)_calc(9%*var(--contrast-wash-gain,1)),transparent)]";

type ButtonProps = {
  label: string;
  shortcut?: string | null;
  icon?: IconSvgElement;
  onClick?: () => void;
  disabled?: boolean;
  className?: string;
  children?: ReactNode;
  tooltip?: boolean;
  pressed?: boolean;
};

function IconButton({
  label,
  shortcut,
  icon,
  onClick,
  disabled,
  className,
  children,
  tooltip = true,
  pressed,
}: ButtonProps) {
  const button = (
    <button
      type="button"
      aria-label={label}
      aria-pressed={pressed}
      onClick={onClick}
      disabled={disabled}
      className={cn(
        TOOLBAR_ICON_BUTTON,
        className,
      )}
    >
      {icon ? (
        <HugeiconsIcon
          icon={icon}
          strokeWidth={1.75}
          className="size-4.5"
        />
      ) : (
        children
      )}
    </button>
  );
  if (!tooltip) return button;
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>{button}</TooltipTrigger>
      <TooltipContent side="top" className="tooltip-compact">
        {shortcut ? (
          <span className="flex items-center gap-1.5">
            {label}
            <ShortcutKbd>
              {shortcut}
            </ShortcutKbd>
          </span>
        ) : (
          label
        )}
      </TooltipContent>
    </Tooltip>
  );
}

function CircleButton(props: ButtonProps) {
  return (
    <IconButton
      {...props}
      className={cn(
        PILL,
        "size-8 rounded-full",
        props.className,
      )}
    />
  );
}

const DOCUMENT_KINDS = new Set(["pdf", "word", "spreadsheet", "presentation"]);

function KindIcon({
  name,
  contentType,
  pasted = false,
  className,
  mono = false,
}: {
  name: string;
  contentType?: string;
  pasted?: boolean;
  className?: string;
  mono?: boolean;
}) {
  const kind = attachmentFileKind(name, contentType);
  return (
    <HugeiconsIcon
      icon={pasted ? TextAlignLeft01Icon : ATTACHMENT_KIND_ICONS[kind]}
      strokeWidth={1.75}
      className={cn(
        "size-4 shrink-0",
        pasted && !mono && "text-muted-foreground",
        !mono && !pasted && ATTACHMENT_KIND_ICON_CLASS[kind],
        className,
      )}
    />
  );
}

const INTERNAL_PAGE_ICONS = {
  history: Clock01Icon,
  downloads: Download01Icon,
  bookmarks: StarIcon,
  editor: ThreeDViewIcon,
} as const;

function TabIcon({ tab }: { tab: BrowserTab }) {
  const [failedFor, setFailedFor] = useState<string | null>(null);
  const entry = currentEntry(tab);
  if (tab.loading) return <Spinner className="size-4 shrink-0" />;
  if (entry.kind === "file")
    return <KindIcon name={entry.name} contentType={entry.contentType} pasted={Boolean(entry.pasteTitle)} />;
  if (entry.kind === "surface") return <SurfaceTabIcon surface={entry.surface} />;
  if (entry.kind === "internal") {
    const icon = INTERNAL_PAGE_ICONS[entry.page];
    return (
      <HugeiconsIcon
        icon={icon}
        strokeWidth={1.75}
        className="mx-px size-3.5 shrink-0"
      />
    );
  }
  if (tab.favicon && failedFor !== tab.favicon) {
    return (
      <img
        src={tab.favicon}
        alt=""
        referrerPolicy="no-referrer"
        onError={() => setFailedFor(tab.favicon)}
        className="size-4 shrink-0 rounded-[3px] object-contain"
      />
    );
  }
  if (entry.kind === "web") {
    const name = fileNameFromUrl(tab.displayUrl ?? entry.url);
    const type = tab.documentType ?? undefined;
    if (DOCUMENT_KINDS.has(attachmentFileKind(name, type)))
      return <KindIcon name={name} contentType={type} />;
  }
  return (
    <HugeiconsIcon
      icon={InternetIcon}
      strokeWidth={1.75}
      className="mx-px size-3.5 shrink-0"
    />
  );
}

function SurfaceTabIcon({ surface }: { surface: SurfaceId }) {
  const icon = useSurfaceViews((state) => state.views[surface]?.icon);
  return (
    <span className="relative mx-px flex shrink-0">
      <HugeiconsIcon icon={icon ?? InternetIcon} strokeWidth={1.75} className="size-3.5" />
      <RunningDot surface={surface} className="absolute -end-1 -top-0.5" />
    </span>
  );
}

function useTabTitle() {
  const t = useT();
  const views = useSurfaceViews((state) => state.views);
  return (tab: BrowserTab, entry: BrowserEntry) => {
    if (tab.customTitle) return tab.customTitle;
    if (tab.title) return tab.title;
    if (entry.kind === "newtab") return t("browser.newTab");
    if (entry.kind === "internal") return t(`browser.pages.${entry.page}`);
    if (entry.kind === "surface") return t(views[entry.surface]?.title ?? "browser.newTab");
    return entry.kind === "web" ? hostOf(entry.url) : entry.name;
  };
}

function NewTabContextMenu({ children }: { children: ReactNode }) {
  const t = useT();
  const newTabShortcut = useShortcutLabel("newBrowserTab");
  const reopenShortcut = useShortcutLabel("reopenBrowserTab");
  const canReopen = useBrowserStore((state) => state.closed.some((item) => item.tab.chat === state.chat));
  return (
    <ContextMenu>
      <ContextMenuTrigger className="contents">{children}</ContextMenuTrigger>
      <ContextMenuContent className="unsloth-plus-menu sidebar-row-menu sidebar-menu w-52" data-new-tab-menu="" data-pill-menu="">
        <SurfaceContextItem id="side" />
        <ContextMenuItem onSelect={() => useBrowserStore.getState().newTab()}>
          <HugeiconsIcon icon={InternetIcon} strokeWidth={1.75} className="size-icon" />
          {t("browser.title")}
          {newTabShortcut ? <ContextMenuShortcut className="text-ui-11">{newTabShortcut}</ContextMenuShortcut> : null}
        </ContextMenuItem>
        <SurfaceContextItem id="activity" />
        <SurfaceContextItem id="files" />
        <SurfaceContextItem id="edits" />
        {canReopen ? (
          <ContextMenuItem onSelect={reopenClosedTab}>
            <HugeiconsIcon icon={UndoIcon} strokeWidth={1.75} className="size-icon" />
            {t("settings.keyboardShortcuts.actions.reopenBrowserTab.label")}
            {isTauri && reopenShortcut ? <ContextMenuShortcut className="text-ui-11">{reopenShortcut}</ContextMenuShortcut> : null}
          </ContextMenuItem>
        ) : null}
      </ContextMenuContent>
    </ContextMenu>
  );
}

function TabContextMenu({ tab, children }: { tab: BrowserTab; children: ReactElement }) {
  // Rename moves focus into the tab; the closing menu mustn't take it back to the tab.
  const keepFocus = useRef(false);
  return (
    <ContextMenu>
      <ContextMenuTrigger asChild={true}>{children}</ContextMenuTrigger>
      <ContextMenuContent
        className={CONTEXT_MENU}
        onCloseAutoFocus={(event) => {
          if (!keepFocus.current) return;
          keepFocus.current = false;
          event.preventDefault();
          // The menu's focus trap held focus while the field mounted, so autoFocus came to nothing.
          focusRenameField(`[data-tab-id="${CSS.escape(tab.id)}"] input`);
        }}
      >
        <TabMenuItems
          P={CONTEXT_TAB_MENU}
          tab={tab}
          strip={true}
          onRename={() => {
            keepFocus.current = true;
            useBrowserStore.getState().setRenamingTab(tab.id);
          }}
        />
      </ContextMenuContent>
    </ContextMenu>
  );
}

/** The tab's name, edited in place: Enter or leaving keeps it, Escape doesn't, empty clears it. */
function TabRenameInput({ tab, title }: { tab: BrowserTab; title: string }) {
  const t = useT();
  const done = useRef(false);
  const finish = (value: string | null) => {
    if (done.current) return;
    done.current = true;
    if (value !== null && value.trim() !== title) renameTabTo(tab, undefined, value);
    useBrowserStore.getState().setRenamingTab(null);
  };
  return (
    <input
      // biome-ignore lint/a11y/noAutofocus: opened from the tab's Rename, to type the name
      autoFocus={true}
      defaultValue={title}
      maxLength={MAX_TAB_TITLE_CHARS}
      aria-label={t("browser.tabMenu.renameLabel")}
      onFocus={(event) => event.currentTarget.select()}
      onBlur={(event) => finish(event.currentTarget.value)}
      onKeyDown={(event) => {
        event.stopPropagation();
        if (event.key === "Enter") finish(event.currentTarget.value);
        else if (event.key === "Escape") finish(null);
      }}
      // The tab drags and activates on these; the field is for typing and selecting.
      onPointerDown={(event) => event.stopPropagation()}
      onClick={(event) => event.stopPropagation()}
      onDoubleClick={(event) => event.stopPropagation()}
      className="min-w-0 flex-1 rounded-full bg-background px-1 text-ui-13 text-foreground outline-none ring-1 ring-ring"
    />
  );
}

const TAB_DRAG_THRESHOLD_PX = 5;
const TAB_SHIFT_TRANSITION = "transform 160ms cubic-bezier(0.2, 0, 0, 1)";

/** Which way a tab slides while another is dragged from slot over target; passed tabs shift one place. */
function tabShift(position: number, slot: number, target: number): -1 | 0 | 1 {
  if (slot < target && position > slot && position <= target) return -1;
  if (target < slot && position >= target && position < slot) return 1;
  return 0;
}

type TabDrag = {
  id: string;
  pointerId: number;
  startX: number;
  grabX: number;
  moved: boolean;
  elements: HTMLElement[];
  lefts: number[];
  widths: number[];
  slot: number;
  step: number;
  target: number;
};

/** Drag a tab to move it; the order changes once, on release: moving tabs mid-drag would move the dragged node and drop its pointer capture. */
function useTabDrag(listRef: RefObject<HTMLDivElement | null>, tabCount: number) {
  const drag = useRef<TabDrag | null>(null);
  // A drag ends in a click on the tab it started on; that click shouldn't count.
  const dragged = useRef(false);
  const reset = () => {
    const current = drag.current;
    drag.current = null;
    if (!current?.moved) return;
    for (const element of current.elements) {
      element.style.transition = "none";
      element.style.transform = "";
      element.style.zIndex = "";
    }
    requestAnimationFrame(() => {
      for (const element of current.elements) element.style.transition = "";
    });
  };
  // A tab opened or closed mid-drag makes the measured places wrong: drop the drag.
  // biome-ignore lint/correctness/useExhaustiveDependencies: the tab count is the trigger
  useEffect(() => reset(), [tabCount]);
  const begin = (current: TabDrag, element: HTMLElement) => {
    const list = listRef.current;
    if (!list) return false;
    const elements = [...list.querySelectorAll<HTMLElement>("[data-tab-id]")];
    const slot = elements.indexOf(element);
    if (slot < 0) return false;
    const rects = elements.map((tab) => tab.getBoundingClientRect());
    current.elements = elements;
    current.lefts = rects.map((rect) => rect.left);
    current.widths = rects.map((rect) => rect.width);
    current.slot = slot;
    current.target = slot;
    // Measured now, not on press: selecting the tab can scroll the strip under the pointer.
    current.grabX = current.startX - (rects[slot]?.left ?? 0);
    current.step = (rects[slot]?.width ?? 0) + (Number.parseFloat(getComputedStyle(list).columnGap) || 0);
    for (const [position, tab] of elements.entries()) {
      tab.style.transition = position === slot ? "none" : TAB_SHIFT_TRANSITION;
    }
    element.style.zIndex = "10";
    return true;
  };
  const follow = (current: TabDrag, clientX: number) => {
    const list = listRef.current;
    const element = current.elements[current.slot];
    if (!list || !element) return;
    const width = current.widths[current.slot] ?? 0;
    const natural = current.lefts[current.slot] ?? 0;
    const last = current.lefts.length - 1;
    const first = current.lefts[0] ?? natural;
    const end = (current.lefts[last] ?? natural) + (current.widths[last] ?? width) - width;
    const left = Math.min(Math.max(clientX - current.grabX, first), end);
    element.style.transform = `translateX(${left - natural}px)`;
    // The drop slot nearest where it's held: tabs share one width, so slots are a step apart.
    const target = Math.min(
      Math.max(current.slot + Math.round((left - natural) / (current.step || 1)), 0),
      last,
    );
    if (target === current.target) return;
    current.target = target;
    for (const [position, tab] of current.elements.entries()) {
      if (position === current.slot) continue;
      const shift = tabShift(position, current.slot, target) * current.step;
      tab.style.transform = shift ? `translateX(${shift}px)` : "";
    }
  };
  return {
    consumeClick: () => {
      const was = dragged.current;
      dragged.current = false;
      return was;
    },
    handlers: (tabId: string) => ({
      onPointerDown: (event: ReactPointerEvent<HTMLElement>) => {
        if (event.button !== 0 || (event.target as Element).closest("button")) return;
        dragged.current = false;
        drag.current = {
          id: tabId,
          pointerId: event.pointerId,
          startX: event.clientX,
          grabX: 0,
          moved: false,
          elements: [],
          lefts: [],
          widths: [],
          slot: -1,
          step: 0,
          target: -1,
        };
        event.currentTarget.setPointerCapture(event.pointerId);
        // Selected on press, as Firefox does, so the strip has settled before a drag measures it.
        useBrowserStore.getState().activateTab(tabId);
      },
      onPointerMove: (event: ReactPointerEvent<HTMLElement>) => {
        const current = drag.current;
        if (!current || current.pointerId !== event.pointerId) return;
        if (!current.moved) {
          if (Math.abs(event.clientX - current.startX) < TAB_DRAG_THRESHOLD_PX) return;
          if (!begin(current, event.currentTarget)) return;
          current.moved = true;
          dragged.current = true;
        }
        follow(current, event.clientX);
      },
      onPointerUp: (event: ReactPointerEvent<HTMLElement>) => {
        const current = drag.current;
        if (current?.moved && current.pointerId === event.pointerId) {
          follow(current, event.clientX);
          const { id, target, slot } = current;
          reset();
          if (target !== slot) useBrowserStore.getState().moveTab(id, target);
        } else {
          reset();
        }
      },
      onPointerCancel: reset,
      onLostPointerCapture: reset,
    }),
  };
}

const STRIP_BUTTON =
  "size-[calc(30px*var(--ui-space-scale,1))] text-nav-fg hover:bg-nav-surface-hover hover:text-black dark:hover:text-white";

export function useTabOverflow(listRef: { current: HTMLElement | null }, deps: readonly unknown[]): void {
  // biome-ignore lint/correctness/useExhaustiveDependencies: the tab count and active tab are triggers, read from the DOM
  useEffect(() => {
    const list = listRef.current;
    if (!list) return;
    const update = () => {
      const start = list.scrollLeft > 1;
      const end = list.scrollLeft + list.clientWidth < list.scrollWidth - 1;
      const overflow = start && end ? "both" : start ? "start" : end ? "end" : "";
      if (overflow) list.dataset.overflow = overflow;
      else delete list.dataset.overflow;
    };
    update();
    list.addEventListener("scroll", update, { passive: true });
    const observer = new ResizeObserver(update);
    observer.observe(list);
    return () => {
      list.removeEventListener("scroll", update);
      observer.disconnect();
    };
  }, deps);
}

function TabStrip({
  tabs,
  activeTabId,
  active,
  besideChat,
  allowFullView,
}: { tabs: BrowserTab[]; activeTabId: string | null; active: boolean; besideChat: boolean; allowFullView: boolean }) {
  const t = useT();
  const tabTitle = useTabTitle();
  const fullView = useBrowserStore((state) => state.fullView);
  const renamingTabId = useBrowserStore((state) => state.renamingTabId);
  const chatOnRight = useBrowserPrefsStore((state) => state.chatSide === "right");
  const settingsOpen = useChatRuntimeStore((state) => state.settingsPanelOpen);
  const toggleOverStrip = fullView ? !settingsOpen : !chatOnRight;
  const { activateTab, closeTab, newTab, closePanel, setFullView } =
    useBrowserStore.getState();
  const fullViewShortcut = useShortcutLabel("toggleBrowserFullView");
  useShortcut(
    "toggleBrowserFullView",
    (event) => {
      event.preventDefault();
      const state = useBrowserStore.getState();
      state.setFullView(!state.fullView);
    },
    { enabled: active && allowFullView },
  );
  const listRef = useRef<HTMLDivElement>(null);
  const tabDrag = useTabDrag(listRef, tabs.length);
  useTabOverflow(listRef, [tabs.length, activeTabId]);
  // Tabs shrink to fit first, so this only scrolls once they're at their narrowest.
  // biome-ignore lint/correctness/useExhaustiveDependencies: the active tab and tab count are triggers, read from the DOM
  useEffect(() => {
    listRef.current
      ?.querySelector('[role="tab"][aria-selected="true"]')
      ?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [activeTabId, tabs.length]);
  return (
    // Above the desktop titlebar's drag strip (z-40), which would swallow tab clicks.
    <div
      data-tauri-drag-region={true}
      className="browser-chrome relative z-40 flex h-[calc(var(--studio-chat-header-height,48px)+1px)] w-full min-w-[calc(132px*var(--ui-space-scale,1))] shrink-0 items-center self-end gap-1 border-b border-border/70 pl-1.5 pr-[calc(var(--studio-top-bar-end)+var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px)))]"
    >
      <div
        ref={listRef}
        role="tablist"
        data-tauri-drag-region={true}
        aria-label={t("browser.tabs")}
        onWheel={(event) => {
          if (Math.abs(event.deltaY) > Math.abs(event.deltaX))
            event.currentTarget.scrollLeft += event.deltaY;
        }}
        className="browser-tablist flex min-w-0 flex-initial items-center gap-1 overflow-x-auto overflow-y-hidden"
      >
        {tabs.map((tab) => {
          const active = tab.id === activeTabId;
          const entry = currentEntry(tab);
          const title = tabTitle(tab, entry);
          const local = entry.kind === "web" && !tab.nativeError && localOriginGranted(tab.id, entry.url);
          return (
            <TabContextMenu key={tab.id} tab={tab}>
              <div
                role="tab"
                aria-selected={active}
                tabIndex={0}
                title={title}
                data-tab-id={tab.id}
                {...tabDrag.handlers(tab.id)}
                onClick={() => {
                  if (!tabDrag.consumeClick()) activateTab(tab.id);
                }}
                onAuxClick={(event) => {
                  if (event.button === 1) closeTab(tab.id);
                }}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ")
                    activateTab(tab.id);
                }}
                className={cn(
                  "group/tab relative flex h-[calc(32px*var(--ui-space-scale,1))] min-w-[calc(88px*var(--ui-space-scale,1))] w-60 max-w-60 shrink grow-0 cursor-pointer touch-none select-none items-center gap-1 rounded-full pl-2.5 pr-1.5 text-ui-13 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring",
                  active
                    ? "bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] text-foreground dark:bg-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)]"
                    : "text-muted-foreground hover:bg-[color-mix(in_oklab,var(--foreground)_calc(4%*var(--contrast-wash-gain,1)),transparent)] hover:text-foreground",
                )}
              >
                <TabIcon tab={tab} />
                {renamingTabId === tab.id ? (
                  <TabRenameInput tab={tab} title={title} />
                ) : (
                  <span className="min-w-0 flex-1 overflow-hidden whitespace-nowrap [mask-image:linear-gradient(to_right,black_calc(100%_-_0.625rem),transparent)]">
                    {title}
                  </span>
                )}
                {local ? (
                  <span className="shrink-0 rounded-full bg-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)] px-1.5 text-ui-10 font-medium leading-4 text-muted-foreground">
                    {t("browser.local")}
                  </span>
                ) : null}
                {tab.muted ? (
                  <button
                    type="button"
                    aria-label={t("browser.tabMenu.unmute")}
                    title={t("browser.tabMenu.unmute")}
                    onClick={(event) => {
                      event.stopPropagation();
                      setTabMuted(tab, false);
                    }}
                    className="flex size-5 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground hover:bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)] hover:text-foreground"
                  >
                    <HugeiconsIcon icon={VolumeMute02Icon} strokeWidth={1.75} className="size-3.5" />
                  </button>
                ) : null}
                <button
                  type="button"
                  aria-label={t("browser.closeTab")}
                  onClick={(event) => {
                    event.stopPropagation();
                    closeTab(tab.id);
                  }}
                  className={cn(
                    "flex size-5 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground hover:bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)] hover:text-foreground",
                    !active &&
                      "hidden group-hover/tab:flex group-focus-visible/tab:flex focus-visible:flex",
                  )}
                >
                  <HugeiconsIcon
                    icon={Cancel01Icon}
                    strokeWidth={2}
                    className="size-3"
                  />
                </button>
              </div>
            </TabContextMenu>
          );
        })}
      </div>
      <NewTabContextMenu>
        <IconButton label={t("browser.newTab")} onClick={newTab} className={cn(STRIP_BUTTON, "me-1")}>
          <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-[calc(var(--icon-size)*1.1)]" />
        </IconButton>
      </NewTabContextMenu>
      <span aria-hidden={true} className="-me-1 flex-1" />
      {allowFullView ? (
        <IconButton
          label={t(fullView ? "browser.fullView.exit" : "browser.fullView.enter")}
          shortcut={fullViewShortcut}
          onClick={() => setFullView(!fullView)}
          className={STRIP_BUTTON}
        >
          <HugeiconsIcon
            icon={fullView ? ExitFullViewIcon : EnterFullViewIcon}
            strokeWidth={1.75}
            className="size-[calc(var(--icon-size)*0.95)]"
          />
        </IconButton>
      ) : null}
      {besideChat ? (
        toggleOverStrip ? <span aria-hidden={true} className={cn(STRIP_BUTTON, "shrink-0")} /> : null
      ) : (
        <IconButton label={t("browser.surfaces.closePanel")} onClick={closePanel} className={STRIP_BUTTON}>
          <HugeiconsIcon icon={chatOnRight ? PanelLeftIcon : PanelRightIcon} strokeWidth={1.75} className="size-icon" />
        </IconButton>
      )}
    </div>
  );
}

let handledFocusSequence = 0;

function AddressBar({
  tab,
  leading,
  actions,
  hero = false,
  onLeave,
  clicked = false,
}: {
  tab: BrowserTab | undefined;
  /** Shown in place of the site button. */
  leading?: ReactNode;
  actions?: ReactNode;
  hero?: boolean;
  onLeave?: () => void;
  clicked?: boolean;
}) {
  const t = useT();
  const engine = useBrowserPrefsStore((state) => state.searchEngine);
  const showFullUrl = useBrowserPrefsStore((state) => state.showFullUrl);
  const focusSequence = useBrowserStore((state) => state.focusAddressSequence);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const address = tabAddress(tab);
  const [value, setValue] = useState(address);
  const [editing, setEditing] = useState(false);
  const [typed, setTyped] = useState(false);
  const [browsing, setBrowsing] = useState(clicked);
  const pillRef = useRef<HTMLDivElement>(null);
  const listId = useId();
  const [pendingLanUrl, setPendingLanUrl] = useState<string | null>(null);
  // Typing a local address is what lets it open: never a link, a redirect or the agent.
  function openTypedUrl(url: string) {
    if (!tab) return;
    const open = () => useBrowserStore.getState().navigate(tab.id, { url });
    if (useNativeBrowser.getState().enabled && isPrivateLanUrl(url) && !localOriginGranted(tab.id, url)) {
      void grantLocalOrigin(tab.id, url).then(open).catch((reason) => toast.error(String(reason)));
    } else if (useNativeBrowser.getState().enabled && isLoopbackUrl(url)) {
      void grantLocalOrigin(tab.id, url).then(open, open);
    } else open();
  }
  const shown = editing ? value : address;

  useEffect(() => {
    // Each request once: the bar remounts per tab, and refocusing would leave it editing.
    if (focusSequence === handledFocusSequence) return;
    const input = inputRef.current;
    if (!input) return;
    // The toolbar is hidden here, and the page's own box takes the focus.
    const entry = tab ? currentEntry(tab) : null;
    if (!hero && entry?.kind === "newtab" && (useBrowserStore.getState().floating || !isWebStart(entry))) return;
    if (hero && tab && useBrowserStore.getState().activeTabId !== tab.id) return;
    handledFocusSequence = focusSequence;
    input.focus();
    input.select();
  }, [focusSequence]);

  const entered = useRef(false);
  // biome-ignore lint/correctness/useExhaustiveDependencies: only on mount
  useEffect(() => {
    if (onLeave) inputRef.current?.focus();
  }, []);
  // biome-ignore lint/correctness/useExhaustiveDependencies: onLeave is new each render
  useEffect(() => {
    if (editing) entered.current = true;
    else if (entered.current && pendingLanUrl === null) onLeave?.();
  }, [editing, pendingLanUrl]);

  const go = (url: string) => {
    if (!tab) return;
    if (useNativeBrowser.getState().enabled && isPrivateLanUrl(url) && !localOriginGranted(tab.id, url)) {
      setPendingLanUrl(url);
    } else openTypedUrl(url);
    setEditing(false);
    inputRef.current?.blur();
  };
  const [picked, setPicked] = useState(-1);
  const query = typed ? value : "";
  // biome-ignore lint/correctness/useExhaustiveDependencies: the typed text is the trigger
  const suggestions = useMemo(() => {
    if (!editing || !(typed || browsing)) return [];
    const state = useBrowserStore.getState();
    const tabs = chatTabs(state).flatMap((candidate) => {
      const entry = currentEntry(candidate);
      if (candidate.id === tab?.id || entry.kind !== "web") return [];
      const url = candidate.displayUrl ?? entry.url;
      return [{ id: candidate.id, title: candidate.customTitle ?? (candidate.title || url), url, icon: candidate.favicon }];
    });
    const { bookmarks } = useBrowserBookmarksStore.getState();
    const { history } = useBrowserHistoryStore.getState();
    return query.trim()
      ? addressSuggestions(query, { tabs, bookmarks, history, engine })
      : untypedSuggestions({ tabs, bookmarks, history, current: address });
  }, [editing, browsing, query, engine]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: a new list starts unpicked
  useEffect(() => setPicked(-1), [suggestions]);
  const runSuggestion = (suggestion: AddressSuggestion) => {
    if (suggestion.kind === "tab") {
      setEditing(false);
      inputRef.current?.blur();
      useBrowserStore.getState().activateTab(suggestion.tabId);
      return;
    }
    go(suggestion.url);
  };

  const open = suggestions.length > 0;
  const list = (
    <AddressSuggestionList
      id={listId}
      query={query}
      suggestions={suggestions}
      picked={picked}
      onPick={setPicked}
      onRun={runSuggestion}
    />
  );
  const pill = (
    <div
      ref={pillRef}
      className={cn(
        "flex items-center gap-0.5 rounded-full transition-colors",
        hero ? "h-[calc(52px*var(--ui-space-scale,1))] px-4" : onLeave ? "h-6" : "h-8 px-1",
        URLBAR,
      )}
    >
      {hero ? (
        <HugeiconsIcon icon={Search01Icon} strokeWidth={1.75} aria-hidden={true} className="me-1.5 size-[calc(18px*var(--ui-space-scale,1))] shrink-0 text-muted-foreground" />
      ) : editing ? null : (leading ?? <SiteIdentity address={address} tab={tab} />)}
      <div className="relative min-w-0 flex-1">
        <input
          ref={inputRef}
          value={shown}
          onChange={(event) => {
            setEditing(true);
            setTyped(true);
            setValue(event.target.value);
          }}
          onFocus={(event) => {
            setValue(address);
            setTyped(false);
            setEditing(true);
            event.currentTarget.select();
          }}
          onClick={() => setBrowsing(true)}
          onBlur={() => {
            setEditing(false);
            setBrowsing(false);
          }}
          onKeyDown={(event) => {
            if (event.key === "Escape") {
              setValue(address);
              event.currentTarget.blur();
            }
            if ((event.key === "ArrowDown" || event.key === "ArrowUp") && suggestions.length > 0) {
              event.preventDefault();
              const step = event.key === "ArrowDown" ? 1 : -1;
              setPicked((at) => {
                const next = at + step;
                return next < -1 ? suggestions.length - 1 : next >= suggestions.length ? -1 : next;
              });
            }
          }}
          role="combobox"
          aria-expanded={open}
          aria-autocomplete="list"
          aria-controls={open ? listId : undefined}
          aria-activedescendant={open && picked >= 0 ? `${listId}-${picked}` : undefined}
          placeholder={t("browser.addressPlaceholder")}
          aria-label={t("browser.addressPlaceholder")}
          spellCheck={false}
          autoCapitalize="off"
          autoCorrect="off"
          className={cn(
            "w-full min-w-0 bg-transparent pe-1 pb-px text-foreground outline-none placeholder:text-muted-foreground",
            hero ? "h-10 ps-1 text-ui-16" : onLeave ? "h-6 text-ui-11" : "h-8 text-ui-12p5",
            !hero && (editing ? "ps-2.5" : "ps-0"),
            !editing && address && "text-transparent",
          )}
        />
        {!editing && address ? (
          <span
            aria-hidden={true}
            className="pointer-events-none absolute inset-0 flex items-center ps-0 pe-1 pb-px text-ui-12p5 text-foreground"
          >
            <span className="truncate">{displayAddress(address, showFullUrl)}</span>
          </span>
        ) : null}
      </div>
      {editing || hero ? null : actions}
    </div>
  );
  return (
    <form
      className={hero ? "relative w-full" : "min-w-0 flex-1"}
      onSubmit={(event) => {
        event.preventDefault();
        const chosen = suggestions[picked];
        if (chosen) {
          runSuggestion(chosen);
          return;
        }
        const url = resolveAddress(value, engine);
        if (url) go(url);
      }}
    >
      {hero ? (
        <>
          {pill}
          {open ? (
            <div className="absolute inset-x-0 top-[calc(100%+6px)] z-30 rounded-[calc(12px*var(--ui-space-scale,1)+4px)] border border-border/70 bg-popover p-1 text-popover-foreground shadow-lg">
              {list}
            </div>
          ) : null}
        </>
      ) : (
        <Popover open={open}>
          <PopoverAnchor asChild={true}>{pill}</PopoverAnchor>
          <PopoverContent
            role={undefined}
            align="start"
            sideOffset={3}
            collisionBoundary={pillRef.current?.closest('[data-slot="browser-panel"]') ?? undefined}
            collisionPadding={8}
            onOpenAutoFocus={(event) => event.preventDefault()}
            onCloseAutoFocus={(event) => event.preventDefault()}
            className="browser-menu w-[max(var(--radix-popover-trigger-width),min(20rem,var(--radix-popover-content-available-width)))] gap-0 rounded-[calc(12px*var(--ui-space-scale,1)+4px)] p-1"
          >
            {list}
          </PopoverContent>
        </Popover>
      )}
      <AlertDialog open={pendingLanUrl !== null} onOpenChange={(open) => { if (!open) setPendingLanUrl(null); }}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t("browser.lanGrant.title")}</AlertDialogTitle>
            <AlertDialogDescription>
              {t("browser.lanGrant.description", { origin: pendingLanUrl ? new URL(pendingLanUrl).origin : "" })}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("browser.clearData.cancel")}</AlertDialogCancel>
            <AlertDialogAction onClick={() => { if (pendingLanUrl) openTypedUrl(pendingLanUrl); }}>
              {t("browser.agent.allow")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </form>
  );
}

function SuggestionIcon({ suggestion }: { suggestion: AddressSuggestion }) {
  const glyph = "size-[calc(12.5px*var(--ui-space-scale,1))] mb-px shrink-0 text-muted-foreground";
  if (suggestion.kind === "search") return <HugeiconsIcon icon={Search01Icon} strokeWidth={1.75} className={glyph} />;
  if (suggestion.kind === "go") return <HugeiconsIcon icon={InternetIcon} strokeWidth={1.75} className={glyph} />;
  return (
    <SiteFavicon
      url={suggestion.url}
      icon={suggestion.icon ?? undefined}
      className="size-[calc(12.5px*var(--ui-space-scale,1))] mb-px shrink-0 rounded-[4px]"
      fallbackClassName={glyph}
    />
  );
}

function Matched({ text, query, className }: { text: string; query: string; className?: string }) {
  return (
    <span className={className}>
      {splitMatches(text, query).map((part, index) =>
        // biome-ignore lint/suspicious/noArrayIndexKey: the parts are positional
        index % 2 === 1 ? <strong key={index} className="font-semibold text-foreground">{part}</strong> : <span key={index}>{part}</span>,
      )}
    </span>
  );
}

function AddressSuggestionList({
  id,
  query,
  suggestions,
  picked,
  onPick,
  onRun,
}: {
  id: string;
  query: string;
  suggestions: AddressSuggestion[];
  picked: number;
  onPick: (index: number) => void;
  onRun: (suggestion: AddressSuggestion) => void;
}) {
  const t = useT();
  return (
    <div
      id={id}
      role="listbox"
      aria-label={t("browser.addressSuggestions")}
      data-address-suggestions=""
      className="flex flex-col gap-px"
    >
      {suggestions.map((suggestion, index) => {
        const key = suggestion.kind === "tab" ? `tab:${suggestion.tabId}` : `${suggestion.kind}:${suggestion.url}`;
        return (
          <div
            key={key}
            id={`${id}-${index}`}
            role="option"
            tabIndex={-1}
            aria-selected={index === picked}
            onMouseDown={(event) => event.preventDefault()}
            onMouseMove={() => onPick(index)}
            onClick={() => onRun(suggestion)}
            className="flex h-[calc(26px*var(--ui-space-scale,1))] min-w-0 cursor-pointer items-center gap-2 rounded-full px-2.5 text-ui-11p5 text-foreground aria-selected:bg-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)]"
          >
            <SuggestionIcon suggestion={suggestion} />
            {suggestion.kind === "search" ? (
              <span className="min-w-0 truncate pb-px">{t("browser.searchWeb", { query: suggestion.query })}</span>
            ) : suggestion.kind === "go" ? (
              <Matched text={bareAddress(suggestion.url)} query={query} className="min-w-0 truncate pb-px text-muted-foreground" />
            ) : (
              <span className="flex min-w-0 flex-1 items-baseline gap-1.5 pb-px">
                <Matched text={suggestion.title} query={query} className="min-w-0 shrink truncate" />
                <span className="shrink-0 text-muted-foreground">{"\u2014"}</span>
                <Matched text={bareAddress(suggestion.url)} query={query} className="min-w-0 max-w-[45%] shrink-[2] truncate text-muted-foreground" />
              </span>
            )}
            {suggestion.kind === "tab" ? (
              <span className="ms-auto shrink-0 ps-3 pb-px text-ui-11 text-muted-foreground">{t("browser.switchToTab")}</span>
            ) : null}
          </div>
        );
      })}
    </div>
  );
}

function bareAddress(url: string): string {
  return url.replace(/^https?:\/\//i, "").replace(/^www\./i, "").replace(/\/$/, "");
}

function NewTabSearch({ tabId }: { tabId: string }) {
  const tab = useBrowserStore((state) => state.tabs.find((candidate) => candidate.id === tabId));
  return <AddressBar key={tabId} tab={tab} hero={true} />;
}

/** Over https Studio's fetch checks the certificate, so a page that loaded had a valid one. */
function pageVerified(tab: BrowserTab | undefined): boolean {
  if (!tab) return false;
  const entry = currentEntry(tab);
  if (entry.kind !== "web") return false;
  // A fetched page is cached only once its fetch succeeded, whether or not the frame has drawn it.
  return nativePage(tab) ? !tab.loading && !tab.nativeError : cachedPage(entry) !== undefined;
}

const LEARN_MORE_URL = "https://support.mozilla.org/kb/how-do-i-tell-if-my-connection-is-secure";

function SiteIdentity({ address, tab }: { address: string; tab: BrowserTab | undefined }) {
  const t = useT();
  const [clearOpen, setClearOpen] = useState(false);
  const [open, setOpen] = useState(false);
  const [view, setView] = useState<"site" | "security">("site");
  let url: URL | null = null;
  try {
    url = address ? new URL(address) : null;
  } catch {
    url = null;
  }
  if (!url || !/^https?:$/.test(url.protocol)) {
    return (
      <span className="flex size-[calc(24px*var(--ui-space-scale,1))] shrink-0 items-center justify-center text-muted-foreground">
        <HugeiconsIcon icon={Search01Icon} strokeWidth={1.75} aria-hidden={true} className="size-4" />
      </span>
    );
  }
  const secure = url.protocol === "https:";
  const verified = secure && pageVerified(tab);
  const label = t("browser.siteInfo.label");
  const row =
    "flex w-full cursor-pointer items-center gap-2.5 rounded-full px-3 py-2 text-start text-sm transition-colors hover:bg-accent focus-visible:bg-accent focus-visible:outline-none";
  const iconButton =
    "flex size-7 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring";
  const padlock = secure ? PadlockIcon : PadlockOpenIcon;
  return (
    <>
      <Popover
        open={open}
        onOpenChange={(next) => {
          setOpen(next);
          if (!next) setView("site");
        }}
      >
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <PopoverTrigger asChild={true}>
              <button
                type="button"
                aria-label={label}
                className="flex size-[calc(24px*var(--ui-space-scale,1))] shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)] hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring aria-expanded:bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)] aria-expanded:text-foreground"
              >
                {secure ? (
                  <HugeiconsIcon icon={SiteInfoIcon} strokeWidth={2.25} className="size-4" />
                ) : (
                  <ShieldAlertGlyph strokeWidth={2} className="size-4" />
                )}
              </button>
            </PopoverTrigger>
          </TooltipTrigger>
          <TooltipContent side="top" className="tooltip-compact">
            {label}
          </TooltipContent>
        </Tooltip>
        <PopoverContent align="start" sideOffset={8} className="browser-menu w-80 gap-0 rounded-lg p-1">
          {view === "site" ? (
            <>
              <div className="flex min-w-0 items-center gap-2.5 px-3 py-2">
                <SiteFavicon
                  url={url.href}
                  className="size-4 rounded-[3px]"
                  fallbackClassName="size-4 text-muted-foreground"
                />
                <span className="min-w-0 flex-1 truncate text-sm font-medium text-foreground">{url.host}</span>
              </div>
              <button type="button" className={row} onClick={() => setView("security")}>
                <HugeiconsIcon icon={padlock} strokeWidth={1.75} className="size-icon shrink-0" />
                <span className="flex-1">
                  {t(secure ? "browser.siteInfo.secure" : "browser.siteInfo.insecure")}
                </span>
                <HugeiconsIcon icon={ChevronRightStandardIcon} strokeWidth={2} className="size-4 shrink-0 text-muted-foreground rtl:-scale-x-100" />
              </button>
              <button
                type="button"
                className={row}
                onClick={() => {
                  setOpen(false);
                  setClearOpen(true);
                }}
              >
                <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-icon" />
                {t("browser.menu.clearData")}
              </button>
              <button
                type="button"
                className={row}
                onClick={() => {
                  setOpen(false);
                  useSettingsDialogStore.getState().openDialog("browser");
                }}
              >
                <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} className="size-icon" />
                {t("browser.settings")}
              </button>
            </>
          ) : (
            <>
              <div className="flex items-start gap-1.5 px-1.5 pb-2.5 pt-1.5">
                <button
                  type="button"
                  aria-label={t("browser.siteInfo.back")}
                  className={iconButton}
                  onClick={() => setView("site")}
                >
                  <ArrowLeft strokeWidth={2} className="size-4 rtl:-scale-x-100" />
                </button>
                <div className="min-w-0 flex-1 pt-0.5">
                  <p className="text-sm font-semibold text-foreground">{t("browser.siteInfo.security")}</p>
                  <p className="truncate text-ui-13 text-muted-foreground">{url.host}</p>
                </div>
                <button
                  type="button"
                  aria-label={t("browser.siteInfo.close")}
                  className={iconButton}
                  onClick={() => setOpen(false)}
                >
                  <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-4" />
                </button>
              </div>
              <div className="mx-3 h-px bg-border" />
              <div className="flex gap-3 px-3 pb-2 pt-3">
                <HugeiconsIcon
                  icon={padlock}
                  strokeWidth={1.75}
                  className="size-icon shrink-0 text-muted-foreground"
                />
                <div className="min-w-0 flex-1">
                  <p className="text-sm font-medium text-foreground">
                    {t(secure ? "browser.siteInfo.secureTitle" : "browser.siteInfo.insecureTitle")}
                  </p>
                  <p className="mt-0.5 text-ui-13 leading-relaxed text-muted-foreground">
                    {t(secure ? "browser.siteInfo.secureDescription" : "browser.siteInfo.insecureDescription")}{" "}
                    <button
                      type="button"
                      className="cursor-pointer text-primary underline underline-offset-2 hover:opacity-80"
                      onClick={() => {
                        setOpen(false);
                        useBrowserStore.getState().openUrl(LEARN_MORE_URL, { newTab: true });
                      }}
                    >
                      {t("browser.siteInfo.learnMore")}
                    </button>
                  </p>
                </div>
              </div>
              {verified ? (
                <div className="flex items-center gap-3 px-3 pb-3 pt-1">
                  <HugeiconsIcon
                    icon={CertificateIcon}
                    strokeWidth={1.75}
                    className="size-icon shrink-0 text-muted-foreground"
                  />
                  <span className="text-sm text-foreground">{t("browser.siteInfo.certificateValid")}</span>
                </div>
              ) : null}
            </>
          )}
        </PopoverContent>
      </Popover>
      <ClearBrowsingDataDialog open={clearOpen} onOpenChange={setClearOpen} />
    </>
  );
}

function ZoomBadge({ tab }: { tab: BrowserTab | undefined }) {
  const t = useT();
  const locale = useLocale();
  const preferred = useBrowserPrefsStore((state) => state.defaultZoom);
  if (!canZoom(tab)) return null;
  const zoom = tab.zoom;
  const resetZoom = homeZoom(tab, preferred);
  if (Math.abs(zoom - resetZoom) < 0.001) return null;
  const label = t("browser.menu.zoomReset");
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          onClick={() => useBrowserStore.getState().setZoom(tab.id, resetZoom)}
          className="h-6 shrink-0 cursor-pointer rounded-full bg-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)] px-2 text-ui-12 tabular-nums text-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(12%*var(--contrast-wash-gain,1)),transparent)]"
        >
          {new Intl.NumberFormat(locale, { style: "percent", maximumFractionDigits: 0 }).format(zoom)}
        </button>
      </TooltipTrigger>
      <TooltipContent side="top" className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

const fileOf = (download: BrowserDownload | undefined): File | undefined =>
  download?.blob &&
  withProjectPlace(
    new File([download.blob], download.name, { type: libraryFileType(download.name, download.contentType ?? "") }),
    tabOnlyEdits.has(download.blob) ? undefined : sandboxHtmlOrigins.get(download.blob),
  );

function tabDownload(tab: BrowserTab | undefined): BrowserDownload | undefined {
  if (!tab) return undefined;
  const entry = currentEntry(tab);
  if (entry.kind === "file") {
    const blob = browserFile(entry.fileId);
    return blob
      ? { blob, name: entry.name, contentType: entry.contentType, url: null }
      : undefined;
  }
  const page = pageDownload(tab.id);
  return page
    ? {
        ...page,
        url: tab.displayUrl ?? (entry.kind === "web" ? entry.url : null),
        // Only a temporary page's own flag: otherwise the chat shown when Download is clicked decides.
        temporary: entry.kind === "web" && entry.temporary ? true : undefined,
      }
    : undefined;
}

function webAddress(tab: BrowserTab | undefined): string | null {
  const entry = tab ? currentEntry(tab) : null;
  return entry?.kind === "web" ? (tab?.displayUrl ?? entry.url) : null;
}

function WebActions({ tab, visible }: { tab: BrowserTab | undefined; visible: boolean }) {
  return (
    <>
      <AnnotatePageButton tab={tab} />
      {/* Recent downloads and the one in flight; saving the page itself is in the menu. */}
      <DownloadsButton className={cn(TOOLBAR_ICON_BUTTON, NAV_BUTTON)} visible={visible} />
    </>
  );
}

function showsWebPage(tab: BrowserTab | undefined): boolean {
  return Boolean(
    tab &&
      currentEntry(tab).kind === "web" &&
      !tab.documentType &&
      !tab.loading,
  );
}

function ZoomControl({ tab }: { tab: BrowserTab | undefined }) {
  const t = useT();
  const locale = useLocale();
  const zoomable = canZoom(tab);
  const preferred = useBrowserPrefsStore((state) => state.defaultZoom);
  const resetZoom = zoomable ? homeZoom(tab, preferred) : preferred;
  const zoom = zoomable ? tab.zoom : resetZoom;
  const setZoom = (next: number) =>
    zoomable && useBrowserStore.getState().setZoom(tab.id, next);
  const percent = new Intl.NumberFormat(locale, {
    style: "percent",
    maximumFractionDigits: 0,
  }).format(zoom);
  const step =
    "flex h-full w-8 cursor-pointer items-center justify-center text-muted-foreground hover:text-foreground disabled:cursor-default disabled:opacity-35";
  return (
    <div className="flex items-center gap-2 py-1 pl-3 pr-1 text-sm">
      <span className="flex-1">{t("browser.menu.zoom")}</span>
      <div className="flex h-8 items-center rounded-full border border-border">
        <button
          type="button"
          aria-label={t("browser.menu.zoomOut")}
          disabled={!zoomable || zoom <= (ZOOM_STEPS[0] ?? 0)}
          onClick={() => setZoom(stepZoom(zoom, -1))}
          className={step}
        >
          <HugeiconsIcon
            icon={MinusSignIcon}
            strokeWidth={1.75}
            className="size-3.5"
          />
        </button>
        <span className="min-w-14 border-x border-border text-center tabular-nums">
          {percent}
        </span>
        <button
          type="button"
          aria-label={t("browser.menu.zoomIn")}
          disabled={!zoomable || zoom >= (ZOOM_STEPS[ZOOM_STEPS.length - 1] ?? 5)}
          onClick={() => setZoom(stepZoom(zoom, 1))}
          className={step}
        >
          <HugeiconsIcon
            icon={PlusSignIcon}
            strokeWidth={1.75}
            className="size-3.5"
          />
        </button>
      </div>
      <button
        type="button"
        aria-label={t("browser.menu.zoomReset")}
        disabled={!zoomable || zoom === resetZoom}
        onClick={() => setZoom(resetZoom)}
        className={cn(step, "rounded-full")}
      >
        <HugeiconsIcon icon={UndoIcon} strokeWidth={1.75} className="size-3.5" />
      </button>
    </div>
  );
}

async function takeScreenshot(tab: BrowserTab, page: HTMLElement, t: ReturnType<typeof useT>): Promise<void> {
  const shown = currentEntry(tab);
  const temporary = useChatRuntimeStore.getState().incognito || (shown.kind === "web" && shown.temporary === true);
  let blob: Blob | null;
  try {
    blob = await screenshotPage(tab, page);
  } catch (error) {
    // Declining the browser's prompt is an answer, not a failure.
    if (error instanceof DOMException && error.name === "NotAllowedError") return;
    toast.error(t(error instanceof OtherSurfaceError ? "browser.screenshot.otherSurface" : "browser.screenshot.failed"));
    return;
  }
  if (!blob) {
    toast.error(t("browser.screenshot.failed"));
    return;
  }
  const entry = currentEntry(tab);
  const now = new Date();
  const pad = (value: number) => String(value).padStart(2, "0");
  const stamp = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())} ${pad(now.getHours())}.${pad(now.getMinutes())}.${pad(now.getSeconds())}`;
  const name = `Screenshot ${entry.kind === "web" ? hostOf(entry.url) : tab.title || "page"} ${stamp}.png`.replace(/[\\/:*?"<>|]+/g, "-");
  const download: BrowserDownload = { blob, name, contentType: "image/png", url: null, temporary };
  const attach = useBrowserStore.getState().attachToChat;
  if (attach && (await attach(new File([blob], name, { type: "image/png" })))) {
    toast.success(t("browser.screenshot.added"), {
      action: { label: t("browser.screenshot.save"), onClick: () => void saveBrowserDownload(download) },
    });
    return;
  }
  // The share prompt outlasts the click, so the save dialog needs a fresh one.
  if (saveNeedsClick()) {
    toast.success(t("browser.screenshot.taken"), {
      action: { label: t("browser.screenshot.save"), onClick: () => void saveBrowserDownload(download) },
    });
    return;
  }
  await saveBrowserDownload(download);
}

function PanelMenu({ tab, children }: { tab: BrowserTab | undefined; children?: ReactNode }) {
  const t = useT();
  // Files list their own items first and skip page-only ones.
  const fileTab = tab !== undefined && currentEntry(tab).kind === "file";
  const device = useBrowserStore((state) => state.device);
  const [clearOpen, setClearOpen] = useState(false);
  const editorPreviewShortcut = useShortcutLabel("toggleEditorPreview");
  const webUrl = webAddress(tab);
  const pageSave = fileTab ? undefined : tabDownload(tab);
  const savable = pageSave !== undefined || (showsWebPage(tab) && !tab?.pageError && !nativePage(tab));
  const save = async () => {
    if (pageSave) return saveBrowserDownload(pageSave);
    const entry = tab && currentEntry(tab);
    if (!tab || !webUrl || entry?.kind !== "web") return;
    const cached = cachedPage(entry);
    const fetched = cached?.kind === "html" ? cached : null;
    const shown = await requestFrameSnapshot(tab.id);
    const html = shown ?? fetched?.html;
    if (html) await savePage(html, webUrl, tab.customTitle ?? tab.title, entry.temporary, shown ? undefined : fetched?.base);
    else toast.error(t("linkMenu.saveFailed"));
  };
  const bookmarked = useBookmarkFor(webUrl) !== undefined;
  const toolbarMode = useBrowserPrefsStore((state) => state.bookmarksToolbar);
  // The star's editor opens as the menu closes; focus going back to the menu button would shut it.
  const keepFocus = useRef(false);
  const webPage = showsWebPage(tab);
  // A native view prints through its engine; a framed page from a copy, where frames can print.
  const printable = webPage && (nativePage(tab) || canPrintFrames());
  const triggerRef = useRef<HTMLButtonElement>(null);
  const store = useBrowserStore.getState();
  const mod =
    typeof navigator !== "undefined" &&
    /Mac|iPhone|iPad/.test(navigator.platform)
      ? "⌘"
      : "Ctrl+";
  return (
    <>
      <DropdownMenu>
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <DropdownMenuTrigger asChild={true}>
              <button
                ref={triggerRef}
                type="button"
                aria-label={t("browser.more")}
                className="flex size-7 shrink-0 cursor-pointer items-center justify-center rounded-full text-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring aria-expanded:bg-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)]"
              >
                <HugeiconsIcon icon={MoreHorizontalIcon} strokeWidth={1.75} className="size-4.5" />
              </button>
            </DropdownMenuTrigger>
          </TooltipTrigger>
          <TooltipContent side="top" className="tooltip-compact">
            {t("browser.more")}
          </TooltipContent>
        </Tooltip>
        <DropdownMenuContent
          align="end"
          sideOffset={6}
          className="browser-menu min-w-72 rounded-lg p-1 [&_[data-slot=dropdown-menu-separator]]:mx-3 [&_[data-slot=dropdown-menu-separator]]:my-1.5"
          onCloseAutoFocus={(event) => {
            // A click outside that took focus (the address bar) keeps it.
            const active = document.activeElement;
            const focusedOutside =
              active instanceof HTMLElement &&
              active !== document.body &&
              active !== triggerRef.current &&
              !active.closest('[data-slot="dropdown-menu-content"]');
            if (!keepFocus.current && !focusedOutside) return;
            keepFocus.current = false;
            event.preventDefault();
          }}
        >
          {children ? (
            <>
              {children}
              <DropdownMenuSeparator />
            </>
          ) : null}
          {fileTab ? null : (
          <>
          <DropdownMenuItem
            disabled={!webPage}
            onSelect={() => {
              // The find bar takes focus; the menu button mustn't take it back.
              keepFocus.current = true;
              requestFind(BROWSER_FIND_TARGET);
            }}
          >
            {t("browser.menu.find")}
            <DropdownMenuShortcut>{mod}F</DropdownMenuShortcut>
          </DropdownMenuItem>
          <DropdownMenuItem
            disabled={!printable}
            onSelect={() =>
              tab &&
              void printPage(tab).then(
                (printed) => printed || toast.error(t("browser.menu.printFailed")),
              )
            }
          >
            {t("browser.menu.print")}
          </DropdownMenuItem>
          <DropdownMenuItem
            disabled={!webUrl}
            onSelect={() =>
              webUrl &&
              void copyToClipboard(webUrl).then(
                (ok) => ok && toast.success(t("browser.linkCopied")),
              )
            }
          >
            {t("browser.copyLink")}
          </DropdownMenuItem>
          <DropdownMenuItem disabled={!webUrl} onSelect={() => webUrl && openExternalLink(webUrl)}>
            {t("browser.openExternal")}
          </DropdownMenuItem>
          <DropdownMenuItem
            disabled={!savable}
            onSelect={() => void save()}
          >
            {t("browser.downloads.savePage")}
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          </>
          )}
          <ZoomControl tab={tab} />
          <DropdownMenuSeparator />
          {fileTab ? null : (
          <DropdownMenuItem
            disabled={!webPage && device === "off"}
            onSelect={() =>
              store.setDevice(device === "off" ? "mobile" : "off")
            }
          >
            {t(
              device === "off"
                ? "browser.menu.deviceToolbar"
                : "browser.device.close",
            )}
          </DropdownMenuItem>
          )}
          {canScreenshot() ? (
            <DropdownMenuItem
              disabled={!tab}
              onSelect={() => {
                // The innermost page box: with the device toolbar, just the device's width.
                const pages = triggerRef.current?.closest("section")?.querySelectorAll<HTMLElement>("[data-browser-page]");
                const page = pages?.[pages.length - 1];
                if (tab && page) void takeScreenshot(tab, page, t);
              }}
            >
              {t("browser.menu.screenshot")}
            </DropdownMenuItem>
          ) : null}
          {fileTab && !canScreenshot() ? null : <DropdownMenuSeparator />}
          <DropdownMenuSub>
            <DropdownMenuSubTrigger>{t("browser.pages.bookmarks")}</DropdownMenuSubTrigger>
            <DropdownMenuSubContent className="browser-menu min-w-60 rounded-lg p-1 [&_[data-slot=dropdown-menu-separator]]:mx-3 [&_[data-slot=dropdown-menu-separator]]:my-1.5">
              <DropdownMenuItem
                disabled={!webUrl}
                onSelect={() => {
                  keepFocus.current = true;
                  store.bookmarkPage();
                }}
              >
                {t(bookmarked ? "browser.bookmarks.edit" : "browser.bookmarks.bookmarkPage")}
                <DropdownMenuShortcut>{mod}D</DropdownMenuShortcut>
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuLabel className="text-ui-12 font-normal text-muted-foreground">
                {t("browser.bookmarks.toolbar")}
              </DropdownMenuLabel>
              <DropdownMenuRadioGroup
                value={toolbarMode}
                onValueChange={(value) =>
                  useBrowserPrefsStore.getState().setBookmarksToolbar(value as BookmarksToolbarMode)
                }
              >
                <DropdownMenuRadioItem value="always">{t("browser.bookmarks.toolbarAlways")}</DropdownMenuRadioItem>
                <DropdownMenuRadioItem value="newtab">{t("browser.bookmarks.toolbarNewTab")}</DropdownMenuRadioItem>
                <DropdownMenuRadioItem value="never">{t("browser.bookmarks.toolbarNever")}</DropdownMenuRadioItem>
              </DropdownMenuRadioGroup>
              <DropdownMenuSeparator />
              <DropdownMenuItem onSelect={() => store.openInternal("bookmarks")}>
                {t("browser.bookmarks.manage")}
              </DropdownMenuItem>
            </DropdownMenuSubContent>
          </DropdownMenuSub>
          <DropdownMenuItem onSelect={() => store.openInternal("downloads")}>
            {t("browser.pages.downloads")}
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => store.openInternal("history")}>
            {t("browser.pages.history")}
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => store.openInternal("editor")}>
            {t("browser.pages.editor")}
            {editorPreviewShortcut ? <DropdownMenuShortcut>{editorPreviewShortcut}</DropdownMenuShortcut> : null}
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => setClearOpen(true)}>
            {t("browser.menu.clearData")}
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem onSelect={() => useSettingsDialogStore.getState().openDialog("browser")}>
            {t("browser.settings")}
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <ClearBrowsingDataDialog open={clearOpen} onOpenChange={setClearOpen} />
    </>
  );
}

function nativePage(tab: BrowserTab | undefined): boolean {
  return Boolean(tab && currentEntry(tab).kind === "web" && hasNativeView(tab.id));
}

function UnsentDot({ tab, annotating }: { tab: BrowserTab; annotating: boolean }) {
  const t = useT();
  const count = useAnnotateMarks((state) => (annotating ? 0 : markCount(tab, state.documents)));
  if (count === 0) return null;
  const label = t(count === 1 ? "browser.annotate.countOne" : "browser.annotate.countMany", { count });
  return <span role="img" aria-label={label} title={label} className="absolute top-0 right-0 size-2 rounded-full bg-primary ring-2 ring-background" />;
}

/** How a tab is annotated: a framed page, a native view, or Studio's own markup (new tab,
 *  internal pages, documents, errors). Null while loading. Files use Request edits. */
function annotateMode(tab: BrowserTab | undefined, native: boolean): "frame" | "native" | "dom" | null {
  if (!tab) return null;
  const entry = currentEntry(tab);
  if (entry.kind === "newtab" || entry.kind === "internal") return "dom";
  if (entry.kind !== "web" || tab.loading) return null;
  if (native) return tab.nativeError ? "dom" : "native";
  return tab.documentType || tab.pageError ? "dom" : "frame";
}

/** Ask about the page, as with a file's Request edits. */
function AnnotatePageButton({ tab }: { tab: BrowserTab | undefined }) {
  const t = useT();
  const canAnnotate = useBrowserStore((state) => state.sendAnnotations !== null);
  const annotating = useBrowserStore((state) => tab !== undefined && state.annotateTabId === tab.id);
  const native = useNativeBrowser((state) => state.enabled);
  if (!canAnnotate) return null;
  return (
    <IconButton
      label={t("browser.annotate.page")}
      pressed={annotating}
      disabled={annotateMode(tab, native) === null}
      onClick={() => tab && useBrowserStore.getState().setAnnotating(annotating ? null : tab.id)}
      className={cn(
        "relative",
        ANNOTATE_BUTTON,
        annotating &&
          "bg-wash-12 text-foreground hover:bg-wash-18 hover:text-foreground dark:bg-wash-20 dark:hover:bg-wash-25",
      )}
    >
      <HugeiconsIcon icon={SquareDashedMousePointerIcon} strokeWidth={1.75} className={ANNOTATE_GLYPH} />
      {tab ? <UnsentDot tab={tab} annotating={annotating} /> : null}
    </IconButton>
  );
}

/** Keyboard focus survives a layout switch that unmounts the pressed button; a mouse press is left alone. */
function focusAfterLayout(selector: string): void {
  if (!document.activeElement?.matches(":focus-visible")) return;
  requestAnimationFrame(() =>
    requestAnimationFrame(() =>
      document.querySelector<HTMLElement>(`[data-slot="browser-panel"] ${selector}`)?.focus({ preventScroll: true }),
    ),
  );
}

const SHOWN_TAB = '[role="tab"][aria-selected="true"]';

function canGoBackIn(tab: BrowserTab | undefined): boolean {
  const native = nativePage(tab);
  return Boolean(
    tab && (tab.index > 0 || tab.pageHistory?.back || (native && (tab.nativeError || tab.nativeHistory?.back))),
  );
}

function goBackIn(tab: BrowserTab | undefined): void {
  if (!tab) return;
  const native = nativePage(tab);
  if (native && tab.nativeError && returnToNativePage(tab.id)) return;
  if (native && tab.nativeHistory?.back) nativeAction(tab.id, "back");
  else if (!tab.pageHistory?.back || !sendFrameCommand(tab.id, { command: "go", delta: -1 })) {
    useBrowserStore.getState().goBack(tab.id);
  }
}

const FLOATING_BUTTON = "size-6 rounded-[7px]";
const FLOATING_GLYPH = "size-3.5";
const DOUBLE_CLICK_MS = 500;

function FloatingBar({ tab, active }: { tab: BrowserTab | undefined; active: boolean }) {
  const t = useT();
  const tabTitle = useTabTitle();
  const chatOnRight = useBrowserPrefsStore((state) => state.chatSide === "right");
  const fullViewShortcut = useShortcutLabel("toggleBrowserFullView");
  const { setFloating, setFullView, closePanel } = useBrowserStore.getState();
  useShortcut(
    "toggleBrowserFullView",
    (event) => {
      event.preventDefault();
      setFullView(true);
    },
    { enabled: active },
  );
  const entry = tab && currentEntry(tab);
  const blank = entry?.kind === "newtab";
  const title = tab ? tabTitle(tab, currentEntry(tab)) : t("browser.title");
  const [typingFor, setTypingFor] = useState<string | null>(null);
  const typing = tab !== undefined && typingFor === tab.id && entry?.kind !== "file";
  const typingSince = useRef(0);
  const typingClicked = useRef(false);
  const type = (clicked: boolean) => {
    if (!tab || entry?.kind === "file") return;
    typingClicked.current = clicked;
    typingSince.current = performance.now();
    setTypingFor(tab.id);
  };
  const focusSequence = useBrowserStore((state) => state.focusAddressSequence);
  const seenSequence = useRef(focusSequence);
  // biome-ignore lint/correctness/useExhaustiveDependencies: each request once
  useEffect(() => {
    if (seenSequence.current === focusSequence) return;
    seenSequence.current = focusSequence;
    if (!blank) type(false);
  }, [focusSequence]);
  const glyph = (icon: IconSvgElement) => (
    <HugeiconsIcon icon={icon} strokeWidth={1.75} className={FLOATING_GLYPH} />
  );
  return (
    <div
      onPointerDown={(event) => startFloatingGesture(event, "move")}
      onPointerEnter={announceGrab}
      onDoubleClick={(event) => {
        const target = event.target as Element;
        if (target.closest("button:not([data-floating-handle])")) return;
        if (target.closest("input") && performance.now() - typingSince.current > DOUBLE_CLICK_MS) return;
        setFloating(false);
      }}
      className="browser-chrome flex h-[calc(30px*var(--ui-space-scale,1))] shrink-0 cursor-grab touch-none select-none items-center gap-px border-b border-border/70 px-1"
    >
      <IconButton label={t("browser.back")} tooltip={false} disabled={!canGoBackIn(tab)} onClick={() => goBackIn(tab)} className={FLOATING_BUTTON}>
        <ArrowLeft strokeWidth={NAV_STROKE} className={FLOATING_GLYPH} />
      </IconButton>
      {typing ? (
        <AddressBar key={tab.id} tab={tab} clicked={typingClicked.current} leading={<span aria-hidden={true} />} onLeave={() => setTypingFor(null)} />
      ) : (
      <button
        type="button"
        data-floating-handle=""
        aria-label={t("browser.floating.handle")}
        aria-description={entry?.kind === "file" ? undefined : t("browser.addressPlaceholder")}
        onKeyDown={nudgeFloating}
        onClick={() => {
          if (!lastPressDragged()) type(true);
        }}
        className="flex h-6 min-w-0 flex-1 cursor-grab items-center gap-1.5 rounded-[7px] px-1 text-start text-ui-11 text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring [&_img]:size-3.5 [&_svg]:size-3"
      >
        {tab ? <TabIcon tab={tab} /> : null}
        <span className="min-w-0 flex-1 truncate">{title}</span>
      </button>
      )}
      <IconButton
        label={t("browser.fullView.enter")}
        shortcut={fullViewShortcut}
        onClick={() => {
          setFullView(true);
          focusAfterLayout(SHOWN_TAB);
        }}
        className={FLOATING_BUTTON}
      >
        {glyph(EnterFullViewIcon)}
      </IconButton>
      <IconButton
        label={t("browser.floating.dock")}
        onClick={() => {
          setFloating(false);
          focusAfterLayout(SHOWN_TAB);
        }}
        className={FLOATING_BUTTON}
      >
        {glyph(chatOnRight ? LayoutAlignLeftIcon : LayoutAlignRightIcon)}
      </IconButton>
      <IconButton label={t("browser.floating.close")} onClick={closePanel} className={FLOATING_BUTTON}>
        {glyph(Cancel01Icon)}
      </IconButton>
    </div>
  );
}

const FloatableContext = createContext(false);

function FloatButton() {
  const t = useT();
  if (!useContext(FloatableContext)) return null;
  return (
    <IconButton
      label={t("browser.floating.enter")}
      onClick={() => {
        useBrowserStore.getState().setFloating(true);
        focusAfterLayout("[data-floating-handle]");
      }}
      className={NAV_BUTTON}
    >
      <HugeiconsIcon icon={PictureInPictureOnIcon} strokeWidth={1.75} className={NAV_ICON} />
    </IconButton>
  );
}

/** `visible`: the panel's chat is shown (BrowserPanel `active`). */
function WebToolbar({ tab, visible }: { tab: BrowserTab | undefined; visible: boolean }) {
  const t = useT();
  const { goForward, reload } = useBrowserStore.getState();
  const native = nativePage(tab);
  const canGoBack = canGoBackIn(tab);
  const canGoForward = Boolean(
    tab && (tab.index < tab.history.length - 1 || tab.pageHistory?.forward || (native && tab.nativeHistory?.forward)),
  );
  const back = () => goBackIn(tab);
  const forward = () => {
    if (!tab) return;
    if (native && tab.nativeHistory?.forward) nativeAction(tab.id, "forward");
    else if (!tab.pageHistory?.forward || !sendFrameCommand(tab.id, { command: "go", delta: 1 })) goForward(tab.id);
  };
  return (
    <>
      <div className="flex shrink-0 items-center gap-0.5">
        <IconButton label={t("browser.back")} tooltip={false} disabled={!canGoBack} onClick={back} className={NAV_BUTTON}>
          <ArrowLeft strokeWidth={NAV_STROKE} className={NAV_ICON} />
        </IconButton>
        <IconButton
          label={t("browser.forward")}
          tooltip={false}
          disabled={!canGoForward}
          onClick={forward}
          className={NAV_BUTTON}
        >
          <ArrowRight strokeWidth={NAV_STROKE} className={NAV_ICON} />
        </IconButton>
        <IconButton
          label={t("browser.reload")}
          tooltip={false}
          disabled={!tab || currentEntry(tab).kind !== "web"}
          onClick={() => {
            if (!tab) return;
            if (native) nativeAction(tab.id, "reload");
            else reload(tab.id);
          }}
          className={NAV_BUTTON}
        >
          <HugeiconsIcon icon={Refresh01Icon} strokeWidth={NAV_STROKE} className={cn(NAV_ICON, "scale-[0.94]")} />
        </IconButton>
      </div>
      <AddressBar
        key={tab?.id ?? "none"}
        tab={tab}
        actions={
          <>
            <ZoomBadge tab={tab} />
            <BookmarkStar url={webAddress(tab)} title={tab?.title ?? ""} favicon={tab?.favicon ?? null} />
          </>
        }
      />
      <div className="browser-web-toolbar-trailing flex shrink-0 items-center gap-0.5">
        <WebActions tab={tab} visible={visible} />
        <FloatButton />
        <PanelMenu tab={tab} />
      </div>
    </>
  );
}

const FILE_VIEW_ICONS: Record<FileViewMode, IconSvgElement> = {
  preview: ViewIcon,
  source: CodeXmlIcon,
  changes: GitCompareIcon,
};

function fileViewModes(hasSource: boolean, diff: string | undefined, rendered = false): FileViewMode[] {
  const base: FileViewMode[] = hasSource ? ["preview", "source"] : diff ? [rendered ? "preview" : "source"] : [];
  return diff ? [...base, "changes"] : base;
}

function FileViewTabs({
  modes,
  current,
  onSelect,
  className,
}: {
  modes: FileViewMode[];
  current: FileViewMode;
  onSelect: (mode: FileViewMode) => void;
  className: string;
}) {
  const t = useT();
  if (modes.length < 2) return null;
  // A file with no preview reads "preview" as its source.
  const selected = modes.includes(current) ? current : modes[0];
  return (
    <div role="tablist" aria-label={t("browser.file.viewMode")} className={className}>
      {modes.map((mode) => (
        <Tooltip key={mode}>
          <TooltipTrigger asChild={true}>
            <button
              type="button"
              role="tab"
              aria-selected={selected === mode}
              aria-label={t(`browser.file.${mode}`)}
              onClick={() => onSelect(mode)}
              className={cn(
                "flex size-7 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                selected === mode
                  ? "bg-background text-foreground shadow-sm dark:bg-card"
                  : "hover:text-foreground",
              )}
            >
              <HugeiconsIcon icon={FILE_VIEW_ICONS[mode]} strokeWidth={1.75} className="size-4" />
            </button>
          </TooltipTrigger>
          <TooltipContent side="bottom" className="tooltip-compact">
            {t(`browser.file.${mode}`)}
          </TooltipContent>
        </Tooltip>
      ))}
    </div>
  );
}

/** HTML and code use the browser chrome; other files keep the floating controls. */
function usesBrowserChrome(entry: Extract<BrowserEntry, { kind: "file" }>): boolean {
  const kind = fileBarKind(entry.name, entry.contentType, entry.plainText);
  return kind === "html" || kind === "code";
}

function BrowserFileToolbar({
  tab,
  entry,
  visible,
}: { tab: BrowserTab; entry: Extract<BrowserEntry, { kind: "file" }>; visible: boolean }) {
  const t = useT();
  const navigate = useNavigate();
  const requestEdits = useBrowserStore((state) => state.requestEdits);
  const canAnnotate = useBrowserStore((state) => state.sendAnnotations !== null);
  const annotating = useBrowserStore((state) => state.annotateTabId === tab.id);
  const view = useBrowserStore((state) => state.fileViews[tab.id]) ?? DEFAULT_FILE_VIEW;
  const { copied, copy } = useCopyFeedback(2000);
  const { goBack, goForward } = useBrowserStore.getState();
  const download = tabDownload(tab);
  const blob = download?.blob;
  const kind = fileBarKind(entry.name, entry.contentType, entry.plainText);
  const hasSource = kind === "html" || kind === "markdown";
  const showsSource = kind === "code" || kind === "text" || (hasSource && view.mode === "source");
  const htmlPreview = kind === "html" && view.mode === "preview";
  const setView = (patch: Partial<FileViewState>) => useBrowserStore.getState().setFileView(tab.id, patch);
  const toggleAnnotating = () =>
    useBrowserStore.getState().setAnnotating(annotating ? null : tab.id);
  const copyContents = () => {
    if (!blob) return;
    void copy(() => blob.text()).then((ok) => {
      if (!ok) toast.error(t("browser.file.copyFailed"));
    });
  };
  const runAgain = () => {
    if (kind === "html") setView({ mode: "preview" });
    useBrowserStore.getState().reload(tab.id);
  };
  const toggleConsole = () =>
    htmlPreview
      ? setView({ consoleOpen: !view.consoleOpen })
      : setView({ mode: "preview", consoleOpen: true });
  const openInNewChat = () => {
    if (!blob) return;
    startLibraryChat(navigate, {
      files: [
        new File([blob], entry.name, { type: entry.contentType || blob.type }),
      ],
    });
  };
  // Null for HTML and SVG, which would run on Studio's origin from a blob URL.
  const tabType = browserTabType(entry.name, entry.contentType || blob?.type || "");
  const openInBrowser = () => {
    if (!blob || !tabType) return;
    const url = URL.createObjectURL(new Blob([blob], { type: tabType }));
    window.open(url, "_blank", "noopener,noreferrer");
    window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
  };
  const consoleLabel = t("browser.file.console");
  const errorBadge =
    view.errorCount > 0 ? (
      <span className="rounded-full bg-destructive px-1.5 text-ui-10 font-medium leading-4 text-destructive-foreground">
        {view.errorCount}
      </span>
    ) : null;
  return (
    <>
      <div className="flex shrink-0 items-center gap-0.5">
        <IconButton
          label={t("browser.back")}
          tooltip={false}
          disabled={tab.index === 0}
          onClick={() => goBack(tab.id)}
          className={NAV_BUTTON}
        >
          <ArrowLeft strokeWidth={NAV_STROKE} className={NAV_ICON} />
        </IconButton>
        <IconButton
          label={t("browser.forward")}
          tooltip={false}
          disabled={tab.index >= tab.history.length - 1}
          onClick={() => goForward(tab.id)}
          className={NAV_BUTTON}
        >
          <ArrowRight strokeWidth={NAV_STROKE} className={NAV_ICON} />
        </IconButton>
        <IconButton
          label={t(kind === "html" ? "browser.file.runAgain" : "browser.reload")}
          tooltip={kind === "html"}
          onClick={runAgain}
          className={NAV_BUTTON}
        >
          <HugeiconsIcon icon={Refresh01Icon} strokeWidth={NAV_STROKE} className={cn(NAV_ICON, "scale-[0.94]")} />
        </IconButton>
      </div>
      <AddressBar
        key={tab.id}
        tab={tab}
        leading={<span aria-hidden={true} className="w-1.5 shrink-0" />}
        actions={
          <>
            <ZoomBadge tab={tab} />
            <FileViewTabs
              modes={fileViewModes(hasSource, entry.diff)}
              current={view.mode}
              onSelect={(mode) => setView({ mode })}
              className="flex shrink-0 items-center gap-0.5"
            />
          </>
        }
      />
      <div className="flex shrink-0 items-center gap-0.5">
        <IconButton
          label={t("browser.file.requestEdits")}
          pressed={canAnnotate ? annotating : undefined}
          // Without a chat to send marks to, stages a prompt naming the file.
          onClick={() =>
            canAnnotate
              ? toggleAnnotating()
              : (requestEdits ?? stageEditsPrompt)(t("browser.file.requestEditsPrompt", { name: entry.name }), fileOf(download))
          }
          className={cn(
            "relative",
            ANNOTATE_BUTTON,
            annotating &&
              "bg-wash-12 text-foreground hover:bg-wash-18 hover:text-foreground dark:bg-wash-20 dark:hover:bg-wash-25",
          )}
        >
          <HugeiconsIcon
            icon={SquareDashedMousePointerIcon}
            strokeWidth={1.75}
            className={ANNOTATE_GLYPH}
          />
          <UnsentDot tab={tab} annotating={annotating} />
        </IconButton>
        {kind === "html" ? (
          <Tooltip>
            <TooltipTrigger asChild={true}>
              <button
                type="button"
                aria-label={consoleLabel}
                aria-pressed={htmlPreview && view.consoleOpen}
                onClick={toggleConsole}
                className={cn(
                  "flex h-8 min-w-8 shrink-0 cursor-pointer items-center justify-center gap-1 rounded-full px-1.5 text-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                  htmlPreview &&
                    view.consoleOpen &&
                    "bg-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)]",
                )}
              >
                <HugeiconsIcon icon={ComputerTerminal01Icon} strokeWidth={1.75} className="size-4.5" />
                {errorBadge}
              </button>
            </TooltipTrigger>
            <TooltipContent side="top" className="tooltip-compact">
              {consoleLabel}
            </TooltipContent>
          </Tooltip>
        ) : null}
        {kind ? (
          <IconButton
            label={copied ? t("browser.file.copied") : t("browser.file.copy")}
            disabled={!blob}
            onClick={copyContents}
            className={cn(NAV_BUTTON, "hidden @[34rem]:flex")}
          >
            <HugeiconsIcon icon={copied ? Tick02Icon : Copy01Icon} strokeWidth={1.75} className="size-4.5" />
          </IconButton>
        ) : null}
        <IconButton
          label={t("browser.download")}
          disabled={!download}
          onClick={() => download && void saveShownFile(download)}
          className={NAV_BUTTON}
        >
          <HugeiconsIcon icon={Download01Icon} strokeWidth={1.75} className="size-4.5" />
        </IconButton>
        <DownloadsButton className={cn(TOOLBAR_ICON_BUTTON, NAV_BUTTON)} visible={visible} idleHidden={true} />
        <FloatButton />
        <PanelMenu tab={tab}>
          <div className="flex items-start gap-3 px-3 py-2 text-sm">
            <KindIcon name={entry.name} contentType={entry.contentType} className="mt-0.5 size-4.5" mono={true} />
            <span className="min-w-0 break-words">{entry.name}</span>
          </div>
          <DropdownMenuSeparator />
          {/* A blob URL can't be handed to another app from the desktop app. */}
          {isTauri || !tabType ? (
            <DropdownMenuItem disabled={!blob} onSelect={openInNewChat}>
              <HugeiconsIcon icon={BubbleChatAddIcon} strokeWidth={1.75} className="size-4" />
              {t("browser.file.newChat")}
            </DropdownMenuItem>
          ) : (
            <DropdownMenuSub>
              <DropdownMenuSubTrigger disabled={!blob}>
                <HugeiconsIcon icon={ArrowUpRight01Icon} strokeWidth={1.75} className="size-4" />
                {t("browser.file.openIn")}
              </DropdownMenuSubTrigger>
              <DropdownMenuSubContent className="browser-menu min-w-52 rounded-lg p-1">
                <DropdownMenuItem onSelect={openInNewChat}>
                  <HugeiconsIcon icon={BubbleChatAddIcon} strokeWidth={1.75} className="size-4.5" />
                  {t("browser.file.newChat")}
                </DropdownMenuItem>
                <DropdownMenuItem onSelect={openInBrowser}>
                  <HugeiconsIcon icon={InternetIcon} strokeWidth={1.75} className="size-4.5" />
                  {t("browser.file.newBrowserTab")}
                </DropdownMenuItem>
              </DropdownMenuSubContent>
            </DropdownMenuSub>
          )}
          {kind ? (
            <DropdownMenuItem disabled={!blob} onSelect={copyContents}>
              <HugeiconsIcon icon={Copy01Icon} strokeWidth={1.75} className="size-4" />
              {t("browser.file.copy")}
            </DropdownMenuItem>
          ) : null}
          {showsSource ? (
            <DropdownMenuCheckboxItem
              checked={view.wrap || kind === "text"}
              disabled={kind === "text"}
              onCheckedChange={(wrap) => setView({ wrap })}
              onSelect={(event) => event.preventDefault()}
            >
              <HugeiconsIcon icon={view.wrap || kind === "text" ? LineWrapDisableIcon : LineWrapIcon} strokeWidth={1.75} className="size-4" />
              {t("browser.file.wrap")}
            </DropdownMenuCheckboxItem>
          ) : null}
        </PanelMenu>
      </div>
    </>
  );
}

function FloatingFileToolbar({
  tab,
  entry,
  visible,
}: { tab: BrowserTab; entry: Extract<BrowserEntry, { kind: "file" }>; visible: boolean }) {
  const t = useT();
  const requestEdits = useBrowserStore((state) => state.requestEdits);
  const canAnnotate = useBrowserStore((state) => state.sendAnnotations !== null);
  const annotating = useBrowserStore((state) => state.annotateTabId === tab.id);
  const view = useBrowserStore((state) => state.fileViews[tab.id]) ?? DEFAULT_FILE_VIEW;
  const { copied, copy } = useCopyFeedback(2000);
  const download = tabDownload(tab);
  const blob = download?.blob;
  // HTML and code take BrowserFileToolbar.
  const kind = fileBarKind(entry.name, entry.contentType, entry.plainText);
  const hasSource = kind === "markdown";
  const media = entry.plainText ? null : mediaKind(entry.name, entry.contentType);
  const timed = media === "video" || media === "audio";
  const showsSource = kind === "text" || (hasSource && view.mode === "source");
  const setView = (patch: Partial<FileViewState>) => useBrowserStore.getState().setFileView(tab.id, patch);
  const toggleAnnotating = () =>
    useBrowserStore.getState().setAnnotating(annotating ? null : tab.id);
  const copyContents = () => {
    if (!blob) return;
    void copy(() => blob.text()).then((ok) => {
      if (!ok) toast.error(t("browser.file.copyFailed"));
    });
  };
  const fileLabel = (
    <>
      <KindIcon
        name={entry.name}
        contentType={entry.contentType}
        pasted={Boolean(entry.pasteTitle)}
        className="size-4.5"
        mono={true}
      />
      <span className="min-w-0 truncate">{entry.pasteTitle ?? fileTitle(entry.name)}</span>
    </>
  );
  return (
    <>
      {kind ? (
      <DropdownMenu>
        <DropdownMenuTrigger asChild={true}>
          <button
            type="button"
            className={cn(
              PILL,
              "flex h-8 min-w-24 max-w-[55%] shrink cursor-pointer items-center gap-2 rounded-full pl-3.5 pr-2.5 text-ui-13p5 text-foreground outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring",
            )}
          >
            {fileLabel}
            <HugeiconsIcon
              icon={ChevronDownStandardIcon}
              strokeWidth={1.75}
              className="size-4 shrink-0 text-muted-foreground"
            />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          align="start"
          sideOffset={6}
          className="browser-menu w-80 max-w-[calc(100vw-2rem)] rounded-lg p-1 [&_[data-slot=dropdown-menu-separator]]:mx-3 [&_[data-slot=dropdown-menu-separator]]:my-1.5"
        >
          <div className="flex items-start gap-3 px-3 py-2 text-sm">
            <KindIcon
              name={entry.name}
              contentType={entry.contentType}
              pasted={Boolean(entry.pasteTitle)}
              className="mt-0.5 size-4.5"
              mono={true}
            />
            <span className="min-w-0 break-words">{entry.pasteTitle ?? entry.name}</span>
          </div>
          <DropdownMenuSeparator />
          <DropdownMenuItem disabled={!blob} onSelect={copyContents}>
            <HugeiconsIcon
              icon={Copy01Icon}
              strokeWidth={1.75}
              className="size-4"
            />
            {t("browser.file.copy")}
          </DropdownMenuItem>
          {showsSource ? (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuCheckboxItem
                checked={view.wrap || kind === "text"}
                disabled={kind === "text"}
                onCheckedChange={(wrap) => setView({ wrap })}
                onSelect={(event) => event.preventDefault()}
              >
                <HugeiconsIcon
                  icon={view.wrap || kind === "text" ? LineWrapDisableIcon : LineWrapIcon}
                  strokeWidth={1.75}
                  className="size-4"
                />
                {t("browser.file.wrap")}
              </DropdownMenuCheckboxItem>
            </>
          ) : null}
        </DropdownMenuContent>
      </DropdownMenu>
      ) : (
        <div
          title={entry.name}
          className={cn(
            PILL_SURFACE,
            "flex h-8 min-w-24 max-w-[55%] shrink items-center gap-2 rounded-full px-3.5 text-ui-13p5 text-foreground",
          )}
        >
          {fileLabel}
        </div>
      )}
      {/* A true circle, glyph centred; the label is its tooltip. A clip or a track has nothing to mark. */}
      {timed ? null : (
        <IconButton
          label={t("browser.file.requestEdits")}
          pressed={canAnnotate ? annotating : undefined}
          // Without a chat to send marks to, stages a prompt naming the file.
          onClick={() =>
            canAnnotate
              ? toggleAnnotating()
              : (requestEdits ?? stageEditsPrompt)(
                  t("browser.file.requestEditsPrompt", { name: entry.name }),
                  fileOf(download),
                )
          }
          className={cn(
            PILL,
            "relative size-8 rounded-full p-0 text-foreground",
            annotating && "text-primary hover:text-primary",
          )}
        >
          <HugeiconsIcon
            icon={SquareDashedMousePointerIcon}
            strokeWidth={1.75}
            className={ANNOTATE_GLYPH}
          />
          <UnsentDot tab={tab} annotating={annotating} />
        </IconButton>
      )}
      <span
        aria-hidden={true}
        className="min-w-0 flex-1 pointer-events-none!"
      />
      <FileViewTabs
        modes={fileViewModes(hasSource, entry.diff, kind === null)}
        current={view.mode}
        onSelect={(mode) => setView({ mode })}
        className={cn(PILL_SURFACE, "flex h-8 shrink-0 items-center gap-0.5 rounded-full p-0.5")}
      />
      <CopySplit tab={tab} entry={entry} blob={blob} copied={copied} onCopyContents={copyContents} />
      {timed ? null : (
        <ScaleMenu
        value={tab.zoom}
        scales={ATTACHMENT_PAGE_SCALES}
        contentClassName="browser-menu"
        onChange={(value) =>
          useBrowserStore
            .getState()
            .setZoom(tab.id, value === "fit" ? 1 : value)
        }
        className={cn(PILL, "mr-0 hidden h-8 pr-2.5 @[28rem]:flex")}
        />
      )}
      <OpenSplit key={entry.fileId} entry={entry} blob={blob} />
      <CircleButton
        label={t("browser.download")}
        icon={Download01Icon}
        disabled={!download}
        onClick={() => download && void saveShownFile(download)}
      />
      <DownloadsButton className={cn(PILL, "size-8 rounded-full")} visible={visible} idleHidden={true} />
    </>
  );
}

const SPLIT_PILL = cn(
  PILL,
  "flex h-8 shrink-0 items-center rounded-full",
  "has-[[data-state=open]]:bg-[color-mix(in_oklab,var(--pill-bg),var(--foreground)_var(--pill-hover))]",
);
const SPLIT_PART =
  "flex h-full cursor-pointer items-center rounded-full text-ui-13p5 text-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-50";

function SplitChevron() {
  return (
    <HugeiconsIcon
      icon={ChevronDownStandardIcon}
      strokeWidth={1.75}
      className="size-4 shrink-0 text-muted-foreground"
    />
  );
}

type FileEntry = Extract<BrowserEntry, { kind: "file" }>;

function CopySplit({
  tab,
  entry,
  blob,
  copied,
  onCopyContents,
}: {
  tab: BrowserTab;
  entry: FileEntry;
  blob: Blob | undefined;
  copied: boolean;
  onCopyContents: () => void;
}) {
  const t = useT();
  const kind = fileBarKind(entry.name, entry.contentType, entry.plainText);
  const media = entry.plainText ? null : mediaKind(entry.name, entry.contentType);
  // The desktop app's clipboard takes no images (video-registry.ts), so it copies the path instead.
  const images = canCopyVideoFrame();
  const copyImage = () => {
    if (!blob) return;
    // The item is made now, inside the click, and resolves later: Safari refuses a write made after.
    navigator.clipboard.write([new ClipboardItem({ "image/png": asPng(blob) })]).then(
      () => toast.success(t("imageViewer.copied")),
      () => toast.error(t("imageViewer.copyFailed")),
    );
  };
  const copyFrame = () => {
    const video = tabVideo(tab.id);
    if (!video) return;
    void copyVideoFrame(video).then((ok) =>
      ok ? toast.success(t("browser.video.frameCopied")) : toast.error(t("browser.video.copyFrameFailed")),
    );
  };
  const copyPath = () => {
    if (!blob) return;
    void copyToClipboardFrom(() => withLocalCopy(blob, entry.name, (copy) => localCopyPath(copy.id))).then((ok) =>
      ok ? toast.success(t("browser.file.pathCopied")) : toast.error(t("browser.file.copyFailed")),
    );
  };
  const options: { label: string; icon: IconSvgElement; run: () => void }[] = [];
  if (kind) options.push({ label: t("browser.file.copy"), icon: Copy01Icon, run: onCopyContents });
  if (media === "image" && images) options.push({ label: t("imageViewer.copy"), icon: Copy01Icon, run: copyImage });
  if (media === "video" && images) {
    options.push({ label: t("browser.video.copyFrame"), icon: Copy01Icon, run: copyFrame });
  }
  if (isTauri) options.push({ label: t("browser.file.copyPath"), icon: Link01Icon, run: copyPath });
  const [first, ...rest] = options;
  if (!first) return null;
  return (
    <div className={cn(SPLIT_PILL, "hidden @[40rem]:flex")}>
      <Tooltip>
        <TooltipTrigger asChild={true}>
          <button
            type="button"
            aria-label={first.label}
            disabled={!blob}
            onClick={first.run}
            className={cn(SPLIT_PART, rest.length > 0 ? "pl-2.5 pr-1" : "px-2.5")}
          >
            <HugeiconsIcon icon={copied ? Tick02Icon : first.icon} strokeWidth={1.75} className="size-4.5" />
          </button>
        </TooltipTrigger>
        <TooltipContent side="bottom" className="tooltip-compact">
          {first.label}
        </TooltipContent>
      </Tooltip>
      {rest.length > 0 ? (
        <DropdownMenu>
          <DropdownMenuTrigger asChild={true}>
            <button
              type="button"
              disabled={!blob}
              aria-label={t("browser.video.copyOptions")}
              className={cn(SPLIT_PART, "pr-2 pl-1")}
            >
              <SplitChevron />
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" sideOffset={6} className="browser-menu min-w-52 rounded-lg p-1">
            {options.map((option) => (
              <DropdownMenuItem key={option.label} onSelect={option.run}>
                <HugeiconsIcon icon={option.icon} strokeWidth={1.75} className="size-4" />
                {option.label}
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      ) : null}
    </div>
  );
}

function AppIcon({ app }: { app: OpenWithApp }) {
  return app.icon ? (
    <img src={app.icon} alt="" aria-hidden={true} className="size-4.5 shrink-0" />
  ) : (
    <HugeiconsIcon icon={ArrowUpRight01Icon} strokeWidth={1.75} className="size-4.5" />
  );
}

function OpenSplit({ entry, blob }: { entry: FileEntry; blob: Blob | undefined }) {
  const t = useT();
  const navigate = useNavigate();
  const [apps, setApps] = useState<OpenWithApp[] | null>(null);
  const listing = useRef(false);
  // Programs and scripts never open from here (browser_open_with.rs); their folder still does.
  const runsCode = isDangerousDownload(entry.name);
  const tabType = isTauri ? null : browserTabType(entry.name, entry.contentType || blob?.type || "");
  const failed = () => toast.error(t("browser.file.openFailed", { name: entry.name }));
  const listApps = () => {
    if (!isTauri || !blob || runsCode || listing.current) return;
    listing.current = true;
    withLocalCopy(blob, entry.name, (copy) => openWithApps(copy.id)).then(setApps, () => setApps([]));
  };
  const openWith = (app?: string) => {
    if (!blob) return;
    void withLocalCopy(blob, entry.name, (copy) => openLocalCopy(copy.id, app)).catch(failed);
  };
  const reveal = () => {
    if (!blob) return;
    void withLocalCopy(blob, entry.name, (copy) => revealLocalCopy(copy.id)).catch(failed);
  };
  const openInNewChat = () => {
    if (!blob) return;
    startLibraryChat(navigate, {
      files: [new File([blob], entry.name, { type: entry.contentType || blob.type })],
    });
  };
  const openInBrowser = () => {
    if (!blob || !tabType) return;
    const url = URL.createObjectURL(new Blob([blob], { type: tabType }));
    window.open(url, "_blank", "noopener,noreferrer");
    window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
  };
  const defaultApp = apps?.find((app) => app.default) ?? null;
  const primary = isTauri
    ? runsCode
      ? { label: t(revealLabelKey()), run: reveal }
      : { label: t("browser.video.open"), run: () => openWith() }
    : tabType
      ? { label: t("browser.video.open"), run: openInBrowser }
      : { label: t("browser.file.newChat"), run: openInNewChat };
  // Else the menu would only repeat New chat.
  const hasMenu = isTauri || tabType !== null;
  return (
    <div className={SPLIT_PILL} onPointerEnter={listApps} onFocus={listApps}>
      <button
        type="button"
        disabled={!blob}
        onClick={primary.run}
        title={defaultApp ? defaultApp.name : undefined}
        className={cn(SPLIT_PART, hasMenu ? "gap-2 pr-1.5 pl-3" : "gap-2 px-3")}
      >
        {defaultApp && !runsCode ? (
          <AppIcon app={defaultApp} />
        ) : (
          <HugeiconsIcon
            icon={isTauri && runsCode ? Folder01Icon : ArrowUpRight01Icon}
            strokeWidth={1.75}
            className="size-4.5"
          />
        )}
        {primary.label}
      </button>
      {hasMenu ? (
      <DropdownMenu onOpenChange={(open) => open && listApps()}>
        <DropdownMenuTrigger asChild={true}>
          <button
            type="button"
            disabled={!blob}
            aria-label={t("browser.video.openOptions")}
            className={cn(SPLIT_PART, "pr-2.5 pl-1")}
          >
            <SplitChevron />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" sideOffset={6} className="browser-menu min-w-56 rounded-lg p-1">
          {isTauri && !runsCode ? (
            <>
              {apps === null ? (
                <div className="flex h-8 items-center px-2.5">
                  <Spinner className="size-4" />
                </div>
              ) : (
                apps.map((app) => (
                  <DropdownMenuItem key={app.path} onSelect={() => openWith(app.path)}>
                    <AppIcon app={app} />
                    {app.name}
                  </DropdownMenuItem>
                ))
              )}
              {apps?.length === 0 ? (
                <DropdownMenuItem onSelect={() => openWith()}>
                  <HugeiconsIcon icon={ArrowUpRight01Icon} strokeWidth={1.75} className="size-4.5" />
                  {t("browser.video.open")}
                </DropdownMenuItem>
              ) : null}
              <DropdownMenuSeparator />
            </>
          ) : null}
          {isTauri ? (
            <DropdownMenuItem onSelect={reveal}>
              <HugeiconsIcon icon={Folder01Icon} strokeWidth={1.75} className="size-4.5" />
              {t(revealLabelKey())}
            </DropdownMenuItem>
          ) : null}
          {tabType ? (
            <DropdownMenuItem onSelect={openInBrowser}>
              <HugeiconsIcon icon={InternetIcon} strokeWidth={1.75} className="size-4.5" />
              {t("browser.file.newBrowserTab")}
            </DropdownMenuItem>
          ) : null}
          <DropdownMenuItem onSelect={openInNewChat}>
            <HugeiconsIcon icon={BubbleChatAddIcon} strokeWidth={1.75} className="size-4.5" />
            {t("browser.file.newChat")}
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      ) : null}
    </div>
  );
}

const DEVICE_WIDTHS: Record<Exclude<DeviceMode, "off">, number> = {
  mobile: 390,
  tablet: 820,
};

function DeviceBar() {
  const t = useT();
  const device = useBrowserStore((state) => state.device);
  const { setDevice } = useBrowserStore.getState();
  const option = (
    mode: Exclude<DeviceMode, "off">,
    icon: IconSvgElement,
    label: string,
  ) => (
    <button
      type="button"
      aria-pressed={device === mode}
      onClick={() => setDevice(mode)}
      className={cn(
        "flex h-7 cursor-pointer items-center gap-1.5 rounded-full px-3 text-ui-12 transition-colors",
        device === mode
          ? "bg-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)] text-foreground"
          : "text-muted-foreground hover:text-foreground",
      )}
    >
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-3.5" />
      {label}
      <span className="tabular-nums text-muted-foreground">
        {DEVICE_WIDTHS[mode]}
      </span>
    </button>
  );
  return (
    <div className="flex shrink-0 items-center justify-center gap-1 border-t border-border/70 px-2.5 py-1.5">
      {option("mobile", SmartPhone01Icon, t("browser.device.mobile"))}
      {option("tablet", Tablet01Icon, t("browser.device.tablet"))}
      <IconButton
        label={t("browser.device.close")}
        icon={Cancel01Icon}
        onClick={() => setDevice("off")}
        className="ml-1"
      />
    </div>
  );
}

// Floating keeps the side-pane layout, scaled down, so resizing never reflows the page; native pages zoom instead.
const FLOATING_PAGE_STYLE = {
  width: `calc(100% / var(${FLOATING_SCALE_VAR}, 1))`,
  height: `calc(100% / var(${FLOATING_SCALE_VAR}, 1))`,
  margin: 0,
  transform: `scale(var(${FLOATING_SCALE_VAR}, 1))`,
  transformOrigin: "0 0",
} as const;

const MAX_MOUNTED_TABS = 4;
// Hidden pages share the chat's thread; keep only one ordinary page and three drafts.
const MAX_HIDDEN_WEB_PAGES = 1;
const MAX_TYPED_PAGES = 3;
const MAX_LOADING_PAGES = 3;

/** The tabs the panel may keep running: the shown chat's while it is open, and other chats' with entered text. */
function panelTabs(state: { tabs: BrowserTab[]; chat: string }, open: boolean): BrowserTab[] {
  return state.tabs.filter((tab) => (tab.chat === state.chat ? open : tab.typedAt !== undefined));
}

function typedTabIds(tabs: BrowserTab[], activeTabId: string | null): Set<string> {
  const typed = tabs.filter((tab) => tab.typedAt !== undefined && tab.id !== activeTabId).sort((a, b) => (b.typedAt ?? 0) - (a.typedAt ?? 0));
  return new Set(typed.slice(0, MAX_TYPED_PAGES).map((tab) => tab.id));
}

function loadingTabIds(mounted: readonly string[], tabs: BrowserTab[], activeTabId: string | null): Set<string> {
  const loading = new Set(tabs.filter((tab) => tab.loading && tab.id !== activeTabId && currentEntry(tab).kind === "web").map((tab) => tab.id));
  return new Set([...mounted].reverse().filter((id) => loading.has(id)).slice(0, MAX_LOADING_PAGES));
}

function mountedTabIds(mounted: readonly string[], tabs: BrowserTab[], activeTabId: string): string[] {
  const open = new Set(tabs.map((tab) => tab.id));
  // Unmounting ends the editor preview's live session.
  const kept = new Set(
    tabs.filter((tab) => tab.typedAt !== undefined || isEditorPreviewTab(tab)).map((tab) => tab.id),
  );
  for (const id of loadingTabIds(mounted, tabs, activeTabId)) kept.add(id);
  const recent = [...mounted.filter((id) => id !== activeTabId && open.has(id)), activeTabId];
  return recent.filter((id, index) => index >= recent.length - MAX_MOUNTED_TABS || kept.has(id));
}

function liveTabIds(mounted: readonly string[], tabs: BrowserTab[], activeTabId: string | null): Set<string> {
  const byId = new Map(tabs.map((tab) => [tab.id, tab]));
  // Another panel's pages don't count here: a Compare runs its own.
  const typed = typedTabIds(tabs.filter((tab) => mounted.includes(tab.id)), activeTabId);
  const loading = loadingTabIds(mounted, tabs, activeTabId);
  const live = new Set<string>();
  let hiddenWeb = 0;
  for (const id of [...mounted].reverse()) {
    const tab = byId.get(id);
    if (!tab) continue;
    if (id !== activeTabId && currentEntry(tab).kind === "web" && !typed.has(id) && !loading.has(id)) {
      if (hiddenWeb >= MAX_HIDDEN_WEB_PAGES) continue;
      hiddenWeb += 1;
    }
    live.add(id);
  }
  return live;
}

function retainedTabs(mounted: readonly string[], tabs: BrowserTab[], activeTabId: string | null) {
  const live = liveTabIds(mounted, tabs, activeTabId);
  const pendingDrafts = tabs.filter((tab) => tab.typedAt !== undefined && mounted.includes(tab.id) && !live.has(tab.id));
  if (pendingDrafts.length) {
    // The pending draft takes the ordinary hidden page's slot while the reader decides.
    for (const tab of tabs) {
      if (tab.id !== activeTabId && tab.typedAt === undefined && currentEntry(tab).kind === "web") live.delete(tab.id);
    }
    for (const tab of pendingDrafts) live.add(tab.id);
    if (tabs.filter((tab) => live.has(tab.id) && currentEntry(tab).kind === "web").length > MAX_TYPED_PAGES + MAX_HIDDEN_WEB_PAGES + 1 && activeTabId) {
      live.delete(activeTabId);
    }
  }
  return { live, pendingDrafts };
}

/** The chat's in-app browser, memoized so chat renders skip it. `active`: its chat is shown.
 *  Not `open`, it only keeps other chats' pages running. */
export const BrowserPanel = memo(function BrowserPanel({
  active: chatShown = true,
  open = true,
  floating = false,
  floatable = false,
  allowFullView = true,
}: { active?: boolean; open?: boolean; floating?: boolean; floatable?: boolean; allowFullView?: boolean }) {
  const t = useT();
  const navigate = useNavigate();
  const active = chatShown && open;
  const tabs = useBrowserStore(useShallow(chatTabs));
  const keepable = useBrowserStore(useShallow((state) => panelTabs(state, open)));
  const activeTabId = useBrowserStore((state) => (open ? state.activeTabId : null));
  const device = useBrowserStore((state) => state.device);
  const annotateTabId = useBrowserStore((state) => state.annotateTabId);
  const fileMode = useBrowserStore((state) => state.fileViews[state.activeTabId ?? ""]?.mode) ?? DEFAULT_FILE_VIEW.mode;
  const tabTitle = useTabTitle();
  const [pageElement, setPageElement] = useState<HTMLDivElement | null>(null);
  const sectionRef = useRef<HTMLElement>(null);
  // A DOM listener, not onKeyDown: a side chat portals into its tab, so its React events bypass this section.
  useEffect(() => {
    const section = sectionRef.current;
    if (!section) return;
    const cycle = (event: KeyboardEvent) => {
      if (!event.ctrlKey || event.metaKey || event.altKey || event.key !== "Tab") return;
      const state = useBrowserStore.getState();
      const shown = chatTabs(state);
      if (shown.length < 2) return;
      event.preventDefault();
      const at = shown.findIndex((tab) => tab.id === state.activeTabId);
      const next = shown[(at + (event.shiftKey ? -1 : 1) + shown.length) % shown.length];
      if (next) state.activateTab(next.id);
    };
    section.addEventListener("keydown", cycle);
    return () => section.removeEventListener("keydown", cycle);
  }, []);
  // Zoom keys, Ctrl+wheel and the View menu zoom the page, not the interface, while focus or the pointer is here.
  useEffect(() => {
    if (!active) return;
    return registerZoomScope({
      contains: (element) => sectionRef.current?.contains(element) ?? false,
      zoom: (direction) => {
        const tabId = useBrowserStore.getState().activeTabId;
        if (tabId) zoomTab(tabId, direction);
      },
      holdsKeys: nativePageHasKeys,
    });
  }, [active]);
  // Studio's find bar searches the page while focus is in here, or when switched to it.
  useEffect(() => {
    if (!active) return;
    return registerBrowserFind(() => sectionRef.current);
  }, [active]);
  const native = useNativeBrowser((state) => state.enabled);
  useEffect(() => (native ? startNativeViews() : undefined), [native]);
  const activeTab = tabs.find((tab) => tab.id === activeTabId);
  const activeEntry = activeTab ? currentEntry(activeTab) : null;
  const [mounted, setMounted] = useState<readonly string[]>(() =>
    activeTabId ? [activeTabId] : [],
  );
  const [selection, setSelection] = useState({ id: activeTabId, previous: activeTabId, mounted });
  if (selection.id !== activeTabId) setSelection({ id: activeTabId, previous: selection.id, mounted });
  if (activeTabId && mounted[mounted.length - 1] !== activeTabId) {
    setMounted(mountedTabIds(mounted, keepable, activeTabId));
  }
  const { live, pendingDrafts } = retainedTabs(mounted, keepable, activeTabId);
  const cancelEviction = () => {
    const previous = keepable.find((tab) => tab.id === selection.previous) ?? pendingDrafts[0];
    if (previous) {
      setMounted(selection.mounted);
      const { chat, revealIn } = useBrowserStore.getState();
      revealIn(previous.chat, previous.id);
      if (previous.chat === chat) return;
      const thread = threadOfChatKey(previous.chat);
      void navigate({ to: "/chat", search: thread ? { thread } : { compare: previous.chat.slice("compare:".length) } });
    }
  };
  const fileTab = activeEntry?.kind === "file";
  const surfaceShown =
    activeEntry?.kind === "surface" || (activeEntry?.kind === "newtab" && !isWebStart(activeEntry));
  const floatingFileControls = activeEntry?.kind === "file" && !usesBrowserChrome(activeEntry);
  const documentShown = fileTab || Boolean(activeTab?.documentType);
  const deviceWidth =
    device !== "off" && activeEntry?.kind === "web"
      ? DEVICE_WIDTHS[device]
      : null;
  const frameAvailable = useFrameAvailable(activeTabId);
  const htmlAnnotating = frameAvailable && activeEntry?.kind === "file" &&
    fileBarKind(activeEntry.name, activeEntry.contentType, activeEntry.plainText) === "html" && fileMode === "preview";
  const pageAnnotating = activeTab && annotateTabId === activeTab.id ? annotateMode(activeTab, native) : null;
  // Only a page native-view.ts shows (its pageRect) is zoomed instead; files and new tabs are DOM.
  const nativeShown = native && activeEntry?.kind === "web" && !activeTab?.nativeError;

  return (
    <section
      ref={sectionRef}
      // Lookups by this slot mean the panel on screen.
      data-slot={open ? "browser-panel" : undefined}
      data-browser-document={documentShown || undefined}
      data-windows-browser={!floating && shouldUseCustomWindowTitlebar() ? (documentShown ? "document" : "web") : undefined}
      aria-label={t("browser.title")}
      // The chat's find skips the browser's chrome; the page is searched as its own target.
      {...{ [FIND_SKIP_ATTRIBUTE]: "" }}
      onKeyDown={(event) => {
        if (
          (event.metaKey || event.ctrlKey) &&
          !event.shiftKey &&
          !event.altKey &&
          event.key.toLowerCase() === "d"
        ) {
          event.preventDefault();
          useBrowserStore.getState().bookmarkPage();
        }
      }}
      className={cn(
        "side-pane-lock-cover relative flex h-full min-h-0 flex-col overflow-hidden bg-background",
        floating ? "rounded-[inherit]" : "pt-[var(--studio-content-top-inset,0px)]",
        documentShown
          ? "[--browser-surface:color-mix(in_oklab,var(--muted)_55%,var(--card))]"
          : "[--browser-surface:var(--background)]",
      )}
    >
      <AlertDialog open={chatShown && pendingDrafts.length > 0} onOpenChange={(open) => { if (!open) cancelEviction(); }}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t("browser.drafts.title")}</AlertDialogTitle>
            <AlertDialogDescription>
              {t("browser.drafts.description", { pages: pendingDrafts.map((tab) => tabTitle(tab, currentEntry(tab))).join(", ") })}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("browser.clearData.cancel")}</AlertDialogCancel>
            <AlertDialogAction onClick={(event) => {
              event.preventDefault();
              for (const tab of pendingDrafts) useBrowserStore.getState().updateTab(tab.id, { typedAt: undefined });
            }}>
              {t("browser.drafts.confirm")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
      <FloatableContext.Provider value={floatable}>
      {/* Not rendered while hidden: it would answer the shown panel's address and bookmark shortcuts. */}
      {!open ? null : floating ? (
        <FloatingBar tab={activeTab} active={active} />
      ) : (
        <TabStrip tabs={tabs} activeTabId={activeTabId} active={active} besideChat={floatable} allowFullView={allowFullView} />
      )}
      {/* Not on the section: before Safari 18.5 container-type makes a stacking context, sinking the strip under the macOS drag strip. */}
      <div className="browser-panel-body @container/browser relative flex min-h-0 flex-1 flex-col overflow-hidden bg-[var(--browser-surface)]">
        {open ? (
          <div
            className={cn(
              "browser-chrome @container flex shrink-0 items-center gap-2 px-2.5",
              // Kept mounted, so its shortcuts still reach the page.
              (floating || surfaceShown) && "!hidden",
              (!activeEntry || activeEntry.kind !== "file") && "browser-web-toolbar flex-wrap",
              floatingFileControls
                ? "browser-file-toolbar pointer-events-none absolute inset-x-0 top-0 z-20 py-2 *:pointer-events-auto"
                : // 1px less at the bottom for the page's top border.
                  "pt-1.5 pb-[calc(var(--spacing)*1.5-1px)]",
            )}
          >
            {activeTab && activeEntry?.kind === "file" ? (
              floatingFileControls ? (
                <FloatingFileToolbar tab={activeTab} entry={activeEntry} visible={active && !floating} />
              ) : (
                <BrowserFileToolbar tab={activeTab} entry={activeEntry} visible={active && !floating} />
              )
            ) : (
              <WebToolbar tab={activeTab} visible={active && !floating && !surfaceShown} />
            )}
          </div>
        ) : null}
        {!open || floatingFileControls || floating || activeEntry?.kind === "surface" ? null : (
          <BookmarksBar tab={activeTab} />
        )}
        {deviceWidth && !floating ? <DeviceBar /> : null}
        {open ? <AgentBar activeTabId={activeTabId} /> : null}
        <div
          ref={setPageElement}
          data-browser-page=""
          data-browser-new-tab={activeEntry?.kind === "newtab" || undefined}
          className={cn(
            "relative min-h-0 flex-1 overflow-hidden",
            floatingFileControls ? "browser-file-page" : !floating && !surfaceShown && "border-t border-border/70",
            documentShown ? "bg-transparent" : "bg-background",
            deviceWidth && "bg-muted/60",
          )}
        >
          {activeTab?.loading ? (
            <div className="absolute inset-x-0 top-0 z-10 h-[2.5px] overflow-hidden">
              <span
                aria-hidden={true}
                className="artifact-loading-line block h-full rounded-full motion-reduce:hidden"
              />
            </div>
          ) : null}
          <div
            data-browser-page=""
            className={cn(
              "relative mx-auto h-full",
              deviceWidth &&
                "border-x border-border/70 bg-background shadow-sm",
            )}
            style={
              floating && !nativeShown
                ? FLOATING_PAGE_STYLE
                : deviceWidth
                  ? { width: `min(100%, ${deviceWidth}px)` }
                  : undefined
            }
          >
            <NewTabSearchContext.Provider value={NewTabSearch}>
              {keepable.map((tab) =>
                live.has(tab.id) ? (
                  <TabView
                    key={tab.id}
                    tab={tab}
                    active={tab.id === activeTabId}
                  />
                ) : null,
              )}
            </NewTabSearchContext.Provider>
          </div>
          {activeTab &&
          activeEntry?.kind === "file" &&
          annotateTabId === activeTab.id &&
          pageElement ? (
            htmlAnnotating ? (
              <WebAnnotateLayer
                key={`${activeTab.id}:${activeEntry.fileId}:${activeTab.reloadKey}`}
                tab={activeTab}
                title={activeEntry.name}
                page={pageElement}
              />
            ) : (
              <AnnotateLayer
                key={`${activeTab.id}:${activeEntry.fileId}`}
                tab={activeTab}
                page={pageElement}
                fileName={activeEntry.name}
              />
            )
          ) : null}
          {activeTab && activeEntry && (pageAnnotating === "frame" || pageAnnotating === "native") ? (
            <WebAnnotateLayer
              key={`${activeTab.id}:${entryKey(activeEntry)}:${activeTab.reloadKey}:${pageAnnotating}`}
              tab={activeTab}
              title={activeTab.title}
              url={webAddress(activeTab) ?? ""}
              page={pageElement}
              native={pageAnnotating === "native"}
            />
          ) : null}
          {activeTab && activeEntry && pageAnnotating === "dom" && pageElement ? (
            <AnnotateLayer
              key={`${activeTab.id}:${entryKey(activeEntry)}:${activeTab.reloadKey}`}
              tab={activeTab}
              page={pageElement}
              fileName={tabTitle(activeTab, activeEntry)}
              url={webAddress(activeTab) ?? undefined}
            />
          ) : null}
        </div>
      </div>
      </FloatableContext.Provider>
    </section>
  );
});
