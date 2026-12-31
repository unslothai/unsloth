// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArrowLeft02Icon,
  ArrowRight02Icon,
  ArrowTurnBackwardIcon,
  Cancel01Icon,
  Download01Icon,
  Edit03Icon,
  FlimSlateIcon,
  ImageIcon,
  MoreHorizontalIcon,
  CursorTextIcon,
} from "@hugeicons/core-free-icons";
import { Folder01Icon } from "@/lib/folder-icons";
import { Copy01Icon } from "@/lib/copy-icon";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type CSSProperties, type ComponentProps, type KeyboardEventHandler, type ReactNode, Suspense, lazy, useContext, useEffect, useRef, useState } from "react";

import { ClearCornerCards } from "@/components/clear-corner-cards";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
} from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { type TranslationKey, useLocale, useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import type { GalleryImage } from "@/features/images/api";
import { type ZoomDirection, registerZoomScope } from "@/features/interface-zoom";
import { type ViewerAnnotations, useEditSession } from "@/features/images/edit-bar/edit-session";
import { StarPointedIcon, TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import { type MediaInset, type MediaZoom, MediaZoomStage } from "./media-zoom";
import { MediaRail, type MediaRailItem } from "./media-rail";
import { MediaTitle } from "./media-title";
import { MediaViewerPlaceContext, ViewerDraft, type ViewerEditDraft } from "./media-viewer-place";
import { type MediaNoun, useProjectSubmenu } from "./project-submenu";
import "@/features/create/create.css";

export interface MediaViewerActions {
  primary?: { label: string; icon: IconSvgElement; onClick: () => void; disabled?: boolean };
  onEdit?: (prompt?: string, references?: string[]) => void;
  onDownload?: () => void;
  viewOriginal?: { label: string; onClick: () => void };
  reveal?: { label: string; onClick: () => void };
  favorite?: boolean;
  onToggleFavorite?: () => void;
  onAddToProject?: (projectId: string) => Promise<{ already: boolean }>;
  onDelete?: () => void;
  deleteLabel?: string;
  copy?: { label: string; onClick: () => void };
}

export interface ViewerEditor {
  read: () => Promise<Blob>;
  galleryId?: string;
  unsent?: boolean;
  temporaryChat?: string;
  before?: () => Promise<Blob>;
  onEdited: (image: GalleryImage, show: boolean, from: string) => void;
}

const ImageEditBar = lazy(() => import("@/features/images/edit-bar/image-edit-bar"));
const ImageEditLayer = lazy(() => import("@/features/images/edit-bar/image-edit-layer"));

export interface MediaViewerGallery {
  onPrevious?: () => void;
  onNext?: () => void;
  items?: readonly MediaRailItem[];
  onPick?: (id: string) => void;
  onMore?: () => void;
}

const MEDIA_ZOOMS = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 5] as const;

const MORE_ACTIONS: Record<MediaNoun, TranslationKey> = {
  image: "library.viewer.moreActionsImage",
  video: "library.viewer.moreActionsVideo",
  clip: "library.viewer.moreActionsClip",
  file: "library.viewer.moreActionsFile",
};

function percent(scale: number, locale: string): string {
  return new Intl.NumberFormat(locale, { style: "percent", maximumFractionDigits: 0 }).format(
    scale,
  );
}

export const FLOATING =
  "bg-card shadow-[0_2px_10px_-2px_rgba(0,0,0,0.14)] hover:bg-[color-mix(in_oklab,var(--card),var(--foreground)_5%)] aria-expanded:bg-[color-mix(in_oklab,var(--card),var(--foreground)_5%)] dark:bg-[color-mix(in_oklab,var(--card),var(--foreground)_6%)] dark:shadow-none dark:hover:bg-[color-mix(in_oklab,var(--card),var(--foreground)_12%)] dark:aria-expanded:bg-[color-mix(in_oklab,var(--card),var(--foreground)_12%)]";

export function ScaleMenu({
  value,
  scales,
  fitScale,
  onChange,
  className,
  contentClassName = "unsloth-plus-menu sidebar-row-menu create-menu create-pill-menu",
  floating = false,
}: {
  value: MediaZoom;
  scales: readonly number[];
  fitScale?: number;
  onChange: (value: MediaZoom) => void;
  className?: string;
  contentClassName?: string;
  floating?: boolean;
}) {
  const t = useT();
  const locale = useLocale();
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          aria-label={t("library.viewer.scale")}
          className={cn(
            "mr-1 flex h-9 shrink-0 items-center gap-1 rounded-full bg-muted px-3.5 text-sm tabular-nums outline-none transition-colors hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring",
            floating && cn("mr-0 h-10 pr-2.5 pl-4", FLOATING),
            className,
          )}
        >
          {percent(value === "fit" ? (fitScale ?? 1) : value, locale)}
          <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={1.75} className="size-4" />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className={cn("w-40", contentClassName)}>
        <DropdownMenuRadioGroup
          value={String(value)}
          onValueChange={(next) => onChange(next === "fit" ? "fit" : Number(next))}
        >
          {scales.map((scale) => (
            <DropdownMenuRadioItem key={scale} value={String(scale)}>
              {percent(scale, locale)}
            </DropdownMenuRadioItem>
          ))}
          {fitScale !== undefined && (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuRadioItem value="fit">{t("library.viewer.fit")}</DropdownMenuRadioItem>
            </>
          )}
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function lightboxInset(rail: boolean, bar: boolean): MediaInset {
  if (typeof window === "undefined") return { top: 0, right: 0, bottom: 0, left: 0 };
  const root = getComputedStyle(document.documentElement);
  const rem = (Number.parseFloat(root.fontSize) || 16) * (Number.parseFloat(root.getPropertyValue("--ui-space-scale")) || 1);
  const phone = window.innerWidth < 640;
  const side = phone ? 12 : 7 * rem;
  const low = window.innerHeight < 480;
  return {
    top: (low ? 3.75 : bar ? 4.75 : 6.5) * rem,
    right: side,
    bottom: low ? (bar ? 6.75 : 1) * rem : ((phone && rail ? 6.5 : bar ? 1.5 : 4.5) + (bar ? 8 : 0)) * rem,
    left: rail && !phone ? 10 * rem : side,
  };
}

function GalleryArrow({
  label,
  icon,
  onClick,
  className,
  style,
}: {
  label: string;
  icon: IconSvgElement;
  onClick?: () => void;
  className?: string;
  style?: CSSProperties;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      disabled={!onClick}
      onClick={onClick}
      style={style}
      className={cn(
        "absolute top-1/2 z-10 flex size-11 -translate-y-1/2 cursor-pointer items-center justify-center rounded-full outline-none transition-[background-color,opacity] focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default disabled:opacity-35",
        FLOATING,
        className,
      )}
    >
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-5" />
    </button>
  );
}

export function ViewerPill({
  icon,
  label,
  floating = true,
  extra = false,
  menu = false,
  className,
  ...props
}: {
  icon: IconSvgElement;
  label: string;
  floating?: boolean;
  extra?: boolean;
  menu?: boolean;
} & ComponentProps<"button">) {
  return (
    <button
      type="button"
      {...props}
      className={cn(
        "flex shrink-0 cursor-pointer items-center gap-2 rounded-full px-4 text-sm font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default disabled:opacity-50",
        floating ? cn("h-10", FLOATING) : "mr-1 h-9 bg-muted hover:bg-accent",
        className,
      )}
    >
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4" />
      <span className={extra ? "max-lg:sr-only" : "max-sm:sr-only"}>{label}</span>
      {menu && (
        <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={1.75} className="-mr-1 size-4 text-muted-foreground" />
      )}
    </button>
  );
}

export function MediaViewer({
  open,
  onOpenChange,
  title,
  onRename,
  meta,
  mark,
  media,
  noun,
  actions,
  tools: viewerTools,
  extra,
  moreItems,
  onKeyDown,
  focusDialog = false,
  flush = false,
  redactFromReload = false,
  variant = "card",
  gallery,
  itemKey,
  closeOnPictureClick = false,
  zoomable = true,
  keepRailRoom = false,
  editor,
  footer,
  children,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  onRename?: (name: string) => void;
  meta?: ReactNode;
  mark?: { label: string; hint: string };
  media: boolean;
  noun: MediaNoun;
  actions: MediaViewerActions;
  tools?: ReactNode;
  extra?: ReactNode;
  moreItems?: ReactNode;
  onKeyDown?: KeyboardEventHandler<HTMLDivElement>;
  // Opens with no control focused, for a body that takes the focus once it has loaded.
  focusDialog?: boolean;
  flush?: boolean;
  redactFromReload?: boolean;
  variant?: "card" | "lightbox";
  gallery?: MediaViewerGallery;
  itemKey?: string;
  closeOnPictureClick?: boolean;
  zoomable?: boolean;
  keepRailRoom?: boolean;
  editor?: ViewerEditor;
  footer?: ReactNode;
  children: ReactNode;
}) {
  const t = useT();
  const [menuOpen, setMenuOpen] = useState(false);
  const [zoom, setZoom] = useState<MediaZoom>("fit");
  const [fitScale, setFitScale] = useState<number | null>(null);
  const [renaming, setRenaming] = useState(false);
  const renameNext = useRef(false);
  const pressedRenaming = useRef(false);
  const [annotations, setAnnotations] = useState<ViewerAnnotations>(() => new Map());
  const [wasOpen, setWasOpen] = useState(open);
  if (open !== wasOpen) {
    setWasOpen(open);
    if (open) setZoom("fit");
    else setAnnotations(new Map());
  }
  const [shownKey, setShownKey] = useState(itemKey);
  if (itemKey !== shownKey) {
    setShownKey(itemKey);
    setRenaming(false);
    setZoom("fit");
  }
  const returnFocus = useRef<{ element: HTMLElement; ring: boolean } | null>(null);
  const project = useProjectSubmenu({ noun, onAddToProject: actions.onAddToProject });
  const lightbox = variant === "lightbox";
  const asked = useContext(MediaViewerPlaceContext);
  const place = lightbox ? asked : null;
  const barStyle: CSSProperties | undefined = place
    ? { ...place.bar, right: "auto", maxWidth: "none", margin: 0, padding: 0 }
    : undefined;
  const iconButton = lightbox
    ? cn(
        "flex size-10 shrink-0 cursor-pointer items-center justify-center rounded-full outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring",
        FLOATING,
      )
    : "flex size-9 shrink-0 items-center justify-center rounded-full outline-none transition-colors hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring aria-expanded:bg-muted";
  const hasMenu = Boolean(
    moreItems ||
      onRename ||
      actions.copy ||
      actions.viewOriginal ||
      actions.reveal ||
      actions.onToggleFavorite ||
      actions.onAddToProject ||
      actions.onDelete,
  );

  const canZoom = open && media && zoomable && fitScale !== null;
  const zoomTo = (direction: ZoomDirection) =>
    setZoom((now) => {
      if (direction === 0 || fitScale === null) return "fit";
      const scale = now === "fit" ? fitScale : now;
      return (
        (direction > 0
          ? MEDIA_ZOOMS.find((step) => step > scale + 0.001)
          : [...MEDIA_ZOOMS].reverse().find((step) => step < scale - 0.001)) ?? now
      );
    });
  const zoomKey = (key: string): boolean => {
    const direction = key === "0" ? 0 : key === "+" || key === "=" ? 1 : key === "-" ? -1 : null;
    if (!canZoom || direction === null) return false;
    zoomTo(direction);
    return true;
  };
  const content = useRef<HTMLDivElement>(null);
  const latestZoom = useRef(zoomTo);
  useEffect(() => {
    latestZoom.current = zoomTo;
  });
  useEffect(() => {
    if (!canZoom) return;
    return registerZoomScope({
      contains: (element) => element === document.body || (content.current?.contains(element) ?? false),
      zoom: (direction) => latestZoom.current(direction),
    });
  }, [canZoom]);
  const editing = open && lightbox && media && noun === "image" && itemKey !== undefined ? editor : undefined;
  const editKey = editing?.unsent ? itemKey : (editing?.galleryId ?? itemKey);
  const tool = useEditSession((state) => (editing ? state.mode : null));
  const shrink = useEditSession((state) => (editing ? state.shrink : 1));
  const rail = lightbox && gallery?.onPick && (gallery.items?.length ?? 0) > 1 ? gallery.items : undefined;

  const zoomMenu = media && zoomable && fitScale !== null && (
    <ScaleMenu
      value={zoom}
      scales={MEDIA_ZOOMS}
      fitScale={fitScale}
      onChange={setZoom}
      floating={lightbox}
      className={lightbox ? "max-[359px]:hidden" : undefined}
    />
  );
  const editDraft = useRef<ViewerEditDraft | null>(null);
  const tools = viewerTools && <ViewerDraft value={editDraft}>{viewerTools}</ViewerDraft>;
  const openEditor = () => actions.onEdit?.(editDraft.current?.prompt, editDraft.current?.references);
  const editButton = actions.onEdit && (
    <ViewerPill
      icon={Edit03Icon}
      label={t("library.viewer.edit")}
      floating={lightbox}
      onClick={openEditor}
    />
  );
  const controls = (
    <>
      {actions.primary && (
        <button
          type="button"
          disabled={actions.primary.disabled}
          onClick={actions.primary.onClick}
          className={
            lightbox
              ? cn(
                  "flex h-10 shrink-0 cursor-pointer items-center gap-2 rounded-full px-4 text-sm font-medium text-foreground outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default disabled:opacity-50",
                  FLOATING,
                )
              : "mr-1 flex h-9 shrink-0 items-center gap-2 rounded-full bg-action px-4 text-sm font-medium text-background outline-none transition-opacity hover:opacity-90 focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50"
          }
        >
          <HugeiconsIcon icon={actions.primary.icon} strokeWidth={1.75} className="size-4" />
          <span className={cn(lightbox && "max-sm:sr-only")}>{actions.primary.label}</span>
        </button>
      )}
      {actions.onDownload && (
        <button
          type="button"
          aria-label={t("library.menu.download")}
          title={t("library.menu.download")}
          onClick={actions.onDownload}
          className={iconButton}
        >
          <HugeiconsIcon icon={Download01Icon} strokeWidth={1.75} className="size-5" />
        </button>
      )}
      {hasMenu && (
        <DropdownMenu open={menuOpen} onOpenChange={setMenuOpen}>
          <DropdownMenuTrigger asChild={true}>
            <button type="button" aria-label={t(MORE_ACTIONS[noun])} className={iconButton}>
              <HugeiconsIcon icon={MoreHorizontalIcon} strokeWidth={1.75} className="size-5" />
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent
            align="end"
            sideOffset={lightbox ? 6 : undefined}
            onCloseAutoFocus={(event) => {
              if (!renameNext.current) return;
              renameNext.current = false;
              event.preventDefault();
              setRenaming(true);
            }}
            className="unsloth-plus-menu sidebar-row-menu create-menu create-pill-menu menu-flat-destructive w-56"
          >
            {moreItems && (
              <>
                {moreItems}
                <DropdownMenuSeparator />
              </>
            )}
            {actions.copy && (
              <>
                <DropdownMenuItem onClick={actions.copy.onClick}>
                  <HugeiconsIcon icon={Copy01Icon} strokeWidth={1.75} className="size-icon" />
                  {actions.copy.label}
                </DropdownMenuItem>
                <DropdownMenuSeparator />
              </>
            )}
            {actions.viewOriginal && (
              <DropdownMenuItem onClick={actions.viewOriginal.onClick}>
                <HugeiconsIcon icon={ArrowTurnBackwardIcon} strokeWidth={1.75} className="size-icon" />
                {actions.viewOriginal.label}
              </DropdownMenuItem>
            )}
            {actions.reveal && (
              <DropdownMenuItem onClick={actions.reveal.onClick}>
                <HugeiconsIcon icon={Folder01Icon} strokeWidth={1.75} className="size-icon" />
                {actions.reveal.label}
              </DropdownMenuItem>
            )}
            {(actions.viewOriginal || actions.reveal) && <DropdownMenuSeparator />}
            {onRename && (
              <DropdownMenuItem
                onClick={() => {
                  renameNext.current = true;
                }}
              >
                <HugeiconsIcon icon={CursorTextIcon} strokeWidth={1.75} className="size-icon" />
                {t("common.rename")}
              </DropdownMenuItem>
            )}
            {actions.onToggleFavorite && (
              <DropdownMenuItem onClick={actions.onToggleFavorite}>
                <HugeiconsIcon
                  icon={StarPointedIcon}
                  strokeWidth={1.75}
                  className={cn("size-icon", actions.favorite && "[&_path]:fill-current")}
                />
                {t(
                  actions.favorite
                    ? "library.menu.removeFromFavorites"
                    : "library.menu.addToFavorites",
                )}
              </DropdownMenuItem>
            )}
            {project.submenu}
            {actions.onDelete && (
              <DropdownMenuItem variant="destructive" onClick={actions.onDelete}>
                <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-icon" />
                {actions.deleteLabel ?? t("common.delete")}
              </DropdownMenuItem>
            )}
          </DropdownMenuContent>
        </DropdownMenu>
      )}
      <DialogClose asChild={true}>
        <button type="button" aria-label={t("common.close")} className={iconButton}>
          <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.75} className="size-5" />
        </button>
      </DialogClose>
    </>
  );

  const galleryArrows =
    gallery && (gallery.onPrevious || gallery.onNext) ? (
              <>
                {gallery.onPrevious ? (
                  <GalleryArrow
                    label={t("imageViewer.previous")}
                    icon={ArrowLeft02Icon}
                    onClick={gallery.onPrevious}
                    className={rail && !place ? "left-3 sm:left-23" : "left-3"}
                  />
                ) : null}
                {gallery.onNext ? (
                  <GalleryArrow
                    label={t("imageViewer.next")}
                    icon={ArrowRight02Icon}
                    onClick={gallery.onNext}
                    className={place ? undefined : "right-3"}
                    style={place ? { right: rail ? place.arrow : place.rail } : undefined}
                  />
                ) : null}
              </>
            ) : null;

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        ref={content}
        showCloseButton={false}
        data-reload-snapshot-sensitive={redactFromReload ? "" : undefined}
        onKeyDown={(event) => {
          onKeyDown?.(event);
          if (event.defaultPrevented) return;
          // Not while typing, or inside a menu, which uses the arrows itself.
          const target = event.target as HTMLElement;
          if (target.closest("input, textarea, video, [role=menu], [role=slider], [role=radiogroup]")) return;
          if (media && !event.metaKey && !event.ctrlKey && zoomKey(event.key)) event.preventDefault();
          if (!gallery || tool) return;
          const step =
            event.key === "ArrowLeft" || (rail && event.key === "ArrowUp")
              ? gallery.onPrevious
              : event.key === "ArrowRight" || (rail && event.key === "ArrowDown")
                ? gallery.onNext
                : undefined;
          if (!step) return;
          event.preventDefault();
          step();
        }}
        onPointerDownCapture={() => {
          pressedRenaming.current = renaming;
        }}
        onEscapeKeyDown={(event) => {
          if (renaming) {
            event.preventDefault();
            setRenaming(false);
            return;
          }
          const field = document.activeElement;
          const typing = field instanceof HTMLTextAreaElement && field.value.trim() !== "" && field.closest("[data-edit-bar]") !== null;
          if (!tool && !typing) return;
          event.preventDefault();
          if (tool) useEditSession.getState().leaveTool();
          else field?.closest<HTMLElement>("[role=dialog]")?.focus({ preventScroll: true });
        }}
        onOpenAutoFocus={(event) => {
          const active = document.activeElement;
          returnFocus.current =
            active instanceof HTMLElement && active !== document.body
              ? { element: active, ring: active.matches(":focus-visible") }
              : null;
          if (editing || focusDialog) {
            event.preventDefault();
            (event.currentTarget as HTMLElement | null)?.focus({ preventScroll: true });
          }
        }}
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          const opener = returnFocus.current;
          returnFocus.current = null;
          if (opener?.element.isConnected && document.activeElement === document.body)
            opener.element.focus({ preventScroll: true, focusVisible: opener.ring } as FocusOptions);
        }}
        overlayClassName={
          lightbox
            ? "media-lightbox-overlay bg-transparent duration-150"
            : undefined
        }
        className={
          lightbox
            ? // The whole window below the desktop titlebar; the picture is the only surface.
              "top-[var(--studio-window-chrome-top,0px)] right-0 bottom-0 left-0 flex h-auto max-h-[calc(100dvh-var(--studio-window-chrome-top,0px))] w-auto max-w-none translate-none flex-col gap-0 overflow-hidden rounded-none bg-transparent p-0 ring-0 duration-150 sm:max-w-none max-sm:h-auto"
            : cn(
                "flex max-w-none flex-col gap-0 overflow-hidden rounded-3xl p-0 sm:max-w-none",
                "h-[calc(100dvh-var(--studio-window-chrome-top,0px)-2rem)] w-[min(92vw,1200px)]",
              )
        }
      >
        {lightbox ? (
          <>
            {/* Clicking around the picture closes, as it does in ChatGPT; a drag to pan never does. */}
            <div
              className="absolute inset-0 flex"
              onClick={(event) => {
                if (pressedRenaming.current) return;
                const target = event.target;
                const picture = target instanceof HTMLImageElement || target instanceof HTMLVideoElement;
                if (tool || (target instanceof Element && target.closest("[data-edit-layer]"))) return;
                if (!picture || (closeOnPictureClick && zoom === "fit")) {
                  onOpenChange(false);
                }
              }}
            >
              {media ? (
                <MediaZoomStage
                  zoom={shrink < 1 && fitScale !== null ? fitScale * shrink : zoom}
                  onFitScale={setFitScale}
                  inset={{
                    ...lightboxInset(rail !== undefined || keepRailRoom, editing !== undefined || Boolean(footer)),
                    ...(place && { left: place.side, right: place.side }),
                  }}
                >
                  {editing && fitScale !== null && (
                    <span aria-hidden="true" className="transparency-checker absolute inset-px -z-10" />
                  )}
                  {children}
                  {editing && editKey && (
                    <Suspense fallback={null}>
                      <ImageEditLayer itemKey={editKey} before={editing.before} />
                    </Suspense>
                  )}
                </MediaZoomStage>
              ) : (
                children
              )}
            </div>
            {rail && gallery?.onPick && (
              <MediaRail
                label={t("imageViewer.thumbnails")}
                items={rail}
                current={itemKey}
                onPick={gallery.onPick}
                onMore={gallery.onMore}
                right={place?.rail}
              />
            )}
            {galleryArrows}
            {editing && editKey && (
              <Suspense fallback={null}>
                <ImageEditBar
                  itemKey={editKey}
                  title={title}
                  editor={editing}
                  annotations={annotations}
                  draftRef={editDraft}
                  onOpenEditor={actions.onEdit && openEditor}
                  style={barStyle}
                  className={
                    rail ? "bottom-4 max-sm:bottom-24 sm:left-12 sm:max-lg:pl-14" : "bottom-4"
                  }
                />
              </Suspense>
            )}
            {footer && (
              <div
                style={barStyle}
                className={cn(
                  "pointer-events-none absolute inset-x-0 z-20 mx-auto max-w-172 px-3",
                  rail ? "bottom-4 max-sm:bottom-24 sm:left-12 sm:max-lg:pl-14" : "bottom-4",
                )}
              >
                <div
                  data-viewer-footer=""
                  className="pointer-events-auto flex w-full items-center gap-4 rounded-[20px] bg-card p-3 pl-5 text-foreground shadow-[var(--composer-shadow,0_0_0_1px_var(--border))] max-sm:flex-col max-sm:items-stretch max-sm:gap-3 max-sm:pl-3"
                >
                  <ClearCornerCards of="[data-viewer-footer]" />
                  {footer}
                </div>
              </div>
            )}
            <div className="pointer-events-none absolute inset-x-0 top-0 z-20 flex items-start gap-2 p-3">
              <div
                className={cn(
                  "pointer-events-auto flex h-10 min-w-0 max-w-[min(28rem,40vw)] items-center gap-2 rounded-full pl-3.5 pr-4",
                  FLOATING,
                  "hover:bg-card dark:hover:bg-[color-mix(in_oklab,var(--card),var(--foreground)_6%)]",
                )}
                title={typeof meta === "string" && meta ? `${title}\n${meta}` : title}
              >
                <HugeiconsIcon icon={noun === "video" ? FlimSlateIcon : ImageIcon} strokeWidth={1.75} className="size-4.5 shrink-0" />
                <MediaTitle title={title} editing={renaming} onEditing={setRenaming} onRename={onRename} className="text-sm font-medium" />
                <DialogDescription className="sr-only">{meta}</DialogDescription>
              </div>
              {mark && (
                <span
                  title={mark.hint}
                  className={cn(
                    "pointer-events-auto flex h-10 max-w-[40vw] shrink-0 items-center rounded-full px-4 text-sm text-muted-foreground max-sm:absolute max-sm:top-15 max-sm:left-3",
                    FLOATING,
                    "hover:bg-card dark:hover:bg-[color-mix(in_oklab,var(--card),var(--foreground)_6%)]",
                  )}
                >
                  <span className="truncate">{mark.label}</span>
                  <span className="sr-only">{mark.hint}</span>
                </span>
              )}
              <div className="pointer-events-auto ml-auto flex shrink-0 items-center gap-2 max-[22.5rem]:gap-1">
                {tools ? null : editButton}
                {(tools || extra) && (
                  <div className="flex items-center gap-2 max-sm:absolute max-sm:right-3 max-sm:top-15">
                    {tools}
                    {extra}
                  </div>
                )}
                {zoomMenu}
                {controls}
              </div>
            </div>
          </>
        ) : (
          <>
            <div className="flex items-center gap-2 py-3 pl-6 pr-4">
              <div className="min-w-0 flex-1">
                <MediaTitle title={title} editing={renaming} onEditing={setRenaming} onRename={onRename} className="text-ui-15 font-medium" />
                <DialogDescription className="mt-0.5 truncate text-ui-13">
                  {meta}
                </DialogDescription>
              </div>
              {tools ?? editButton}
              {extra}
              {zoomMenu}
              {controls}
            </div>
            <div className={cn("relative flex min-h-0 flex-1", !flush && (media ? "px-4 pb-4" : "px-6 pb-6"))}>
              {media ? (
                <MediaZoomStage zoom={zoom} onFitScale={setFitScale}>
                  {children}
                </MediaZoomStage>
              ) : (
                children
              )}
              {galleryArrows}
            </div>
          </>
        )}
        {project.dialog}
      </DialogContent>
    </Dialog>
  );
}
