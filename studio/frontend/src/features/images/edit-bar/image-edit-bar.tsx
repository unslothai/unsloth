// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  CheckmarkCircle02Icon,
  Cancel01Icon,
  CloudIcon,
  Comment01Icon,
  ComputerIcon,
  DragDropVerticalIcon,
  EraserIcon,
  ImageCropIcon,
  ImageIcon,
  PlusSignIcon,
  StopIcon,
  TransparencyIcon,
  Undo03Icon,
  ViewIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { ArrowUpIcon } from "lucide-react";
import { type CSSProperties, type KeyboardEvent, type MouseEvent, type ReactNode, type RefObject, useEffect, useEffectEvent, useImperativeHandle, useMemo, useRef, useState } from "react";

import { ClearCornerCards } from "@/components/clear-corner-cards";
import { holdMessage, placeEdit } from "@/components/image-viewer";
import { FLOATING, type ViewerEditor } from "@/components/media-viewer";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Progress } from "@/components/ui/progress";
import { Slider } from "@/components/ui/slider";
import { Spinner } from "@/components/ui/spinner";
import { ApiProviderLogo } from "@/features/chat/api-provider-logo";
import { formatDownloadBytes } from "@/features/hub/download-manager";
import { type TranslationKey, useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { blobToDataUrl } from "@/lib/image-fit";
import { PaintbrushIcon } from "@/lib/paintbrush-icon";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { submitsOnEnter } from "@/lib/second-click";
import { useEdgeFades } from "@/hooks/use-edge-fades";
import type { GalleryImage } from "../api";
import { ANNOTATION_COLORS } from "../edit-conditioning";
import {
  clearedFrom,
  croppedPicture,
  cutFlatBackground,
  flattened,
  grown,
  hasTransparency,
  onWhite,
  openPicture,
  originalUrl,
  paintedOver,
  pixelsOf,
  toBlob,
  toDataUrl,
  withMarks,
} from "./edit-canvas";
import { lastStep } from "./edit-finish";
import type { UnfinishedEdit } from "./edit-unfinished";
import {
  KEY_COLORS,
  SHAPES,
  cutoutPrompt,
  describePrompt,
  erasePrompt,
  extendPrompt,
  grownBox,
  hasShape,
  keyColorFor,
  shapeRatio,
} from "./edit-geometry";
import { type EditDownload, type EditModelOffer, useEditDownload } from "./edit-download";
import { type EditJob, fetchEditModel, keepCopy, setEditHost, startEdit, stopEdit, useEditJob } from "./edit-job";
import type { ViewerEditDraft } from "@/components/media-viewer-place";
import { type EditModel, type EditSource, checkReferences, editRequest, maxReferences, useEditModels } from "./edit-models";
import { EditModelOffers } from "./edit-offer";
import { type EditMode, useEditSession } from "./edit-session";

const REFERENCE_SIDE = 2048;

const SURFACE = cn(
  FLOATING,
  "hover:bg-card dark:hover:bg-[color-mix(in_oklab,var(--card),var(--foreground)_6%)]",
);

function ToolButton({
  icon,
  label,
  onClick,
  disabled,
  className,
  children,
}: {
  icon: IconSvgElement;
  label: string;
  onClick: () => void;
  disabled?: boolean;
  className?: string;
  children?: ReactNode;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      disabled={disabled}
      onClick={onClick}
      className={cn(
        "flex h-9 shrink-0 cursor-pointer items-center gap-2 rounded-xl px-2.5 text-sm text-foreground/80 outline-none transition-colors hover:bg-wash-8 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default disabled:opacity-40 disabled:hover:bg-transparent",
        className,
      )}
    >
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4.5" />
      {children}
    </button>
  );
}

const Divider = () => <span aria-hidden="true" className="mx-1 h-5 w-px shrink-0 bg-wash-15" />;

function BrushSize() {
  const t = useT();
  const thickness = useEditSession((state) => state.thickness);
  return (
    <Slider
      aria-label={t("imageEdit.brushSize")}
      title={t("imageEdit.brushSize")}
      min={4}
      max={160}
      step={2}
      value={[Math.round(thickness * 1000)]}
      onValueChange={([value]) => useEditSession.getState().set({ thickness: value / 1000 })}
      className="mx-2 w-24 shrink-0 max-sm:w-12 max-[359px]:hidden"
    />
  );
}

const TOOLS: ReadonlyArray<{ id: EditMode | "cutout"; label: TranslationKey; icon: IconSvgElement }> = [
  { id: "markup", label: "imageEdit.markup", icon: PaintbrushIcon },
  { id: "comment", label: "imageEdit.comment", icon: Comment01Icon },
  { id: "cutout", label: "imageEdit.removeBackground", icon: TransparencyIcon },
  { id: "erase", label: "imageEdit.erase", icon: EraserIcon },
  { id: "resize", label: "imageEdit.resize", icon: ImageCropIcon },
];

const BRUSH: Partial<Record<EditMode, number>> = { markup: 0.012, erase: 0.07 };

const TOOL_RUNNING: Record<EditJob["tool"], TranslationKey> = {
  describe: "imageEdit.runningEdit",
  cutout: "imageEdit.runningCutout",
  erase: "imageEdit.runningErase",
  extend: "imageEdit.runningExtend",
};

const percentOf = ({ progress }: EditDownload) =>
  progress && progress.totalBytes > 0 ? Math.min(100, (100 * progress.downloadedBytes) / progress.totalBytes) : null;

function DownloadStatus({ download }: { download: EditDownload }) {
  const t = useT();
  const { offer, phase, progress } = download;
  const percent = percentOf(download);
  return (
    <div className="relative flex items-center gap-3 overflow-hidden rounded-t-[1.625rem] border-b border-border/60 py-1 pr-2 pl-4">
      <Spinner className="size-4 shrink-0" />
      <p role="status" className="min-w-0 flex-1 truncate text-sm">
        {phase === "loading" ? t("imageEdit.loadingModel") : t("imageEdit.downloading", { model: offer.label })}
        {phase === "downloading" && progress && percent !== null && (
          <span className="text-muted-foreground tabular-nums">
            {" · "}
            {t("imageEdit.downloadedOf", {
              percent: Math.floor(percent),
              total: formatDownloadBytes(progress.totalBytes),
            })}
          </span>
        )}
      </p>
      <Button size="sm" variant="ghost" onClick={download.stop}>
        <HugeiconsIcon icon={StopIcon} className="size-3.5 fill-current" />
        {t("imageEdit.stop")}
      </Button>
      {phase === "downloading" && percent !== null && (
        <Progress value={percent} className="absolute inset-x-0 bottom-0 h-0.5 rounded-none" />
      )}
    </div>
  );
}

function JobStatus({ job, elsewhere }: { job: EditJob; elsewhere: boolean }) {
  const t = useT();
  const { progress } = job;
  const steps = progress && progress.total_steps > 0 ? progress : null;
  const seconds = steps?.eta_seconds;
  const download = useEditDownload((state) => state.now);
  const arriving = job.phase === "loading" && download?.phase === "downloading" ? download : null;
  const percent = steps ? Math.min(1, steps.fraction) * 100 : arriving && percentOf(arriving);
  const detail = job.stopping
    ? t("imageEdit.stopping")
    : arriving
      ? `${t("imageEdit.downloading", { model: arriving.offer.label })}${percent === null ? "" : ` · ${Math.floor(percent)}%`}`
      : job.phase === "loading"
      ? t("imageEdit.loadingModel")
      : job.phase === "waiting"
        ? t("imageEdit.waiting")
        : seconds != null && seconds >= 1
          ? seconds < 60
            ? t("imageEdit.secondsLeft", { count: Math.ceil(seconds) })
            : t("imageEdit.minutesLeft", { count: Math.ceil(seconds / 60) })
          : null;
  return (
    <div className={cn("pointer-events-auto relative flex h-13 w-full items-center gap-3 overflow-hidden rounded-full pr-2 pl-5", SURFACE)}>
      <Spinner className="size-4 shrink-0" />
      <p role="status" className="min-w-0 flex-1 truncate text-sm">
        {elsewhere ? t("imageEdit.elsewhere") : t(TOOL_RUNNING[job.tool])}
        {detail && <span className="text-muted-foreground"> · {detail}</span>}
      </p>
      <Button size="sm" variant="ghost" disabled={job.stopping} onClick={stopEdit}>
        <HugeiconsIcon icon={StopIcon} className="size-3.5 fill-current" />
        {t("imageEdit.stop")}
      </Button>
      {percent !== null && <Progress value={percent} className="absolute inset-x-0 bottom-0 h-0.5 rounded-none" />}
    </div>
  );
}

function ModelMenu({
  models,
  model,
  known,
  needs,
  onGet,
  onPick,
  onOpenEditor,
  open,
  onOpenChange,
}: {
  models: readonly EditModel[];
  model: EditModel | null;
  known: boolean;
  needs: string | null;
  onGet: (offer: EditModelOffer) => void;
  onPick: (id: string) => void;
  onOpenEditor?: () => void;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const t = useT();
  const openedAt = useRef(0);
  const choosing = !model && known;
  useEffect(() => {
    if (open) openedAt.current = performance.now();
  }, [open]);
  const groups = [
    { label: t("imageEdit.thisComputer"), icon: ComputerIcon, rows: models.filter((option) => option.kind !== "connected") },
    { label: t("imageEdit.connected"), icon: CloudIcon, rows: models.filter((option) => option.kind === "connected") },
  ].filter((group) => group.rows.length > 0);
  // The offer opens under the pointer: a double click or a held Enter must not start a download.
  const ignoreEarly = (event: KeyboardEvent | MouseEvent) => {
    if (groups.length > 0) return;
    const held = "repeat" in event && event.repeat && event.key === "Enter";
    if (!held && (event.type !== "click" || performance.now() - openedAt.current > 500)) return;
    event.preventDefault();
    event.stopPropagation();
  };
  return (
    <DropdownMenu open={open} onOpenChange={onOpenChange}>
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          aria-label={t("imageEdit.model")}
          title={model ? `${model.label}${model.detail ? ` · ${model.detail}` : ""}` : undefined}
          className={cn(
            "flex h-9 min-w-0 max-w-56 cursor-pointer items-center gap-2 rounded-full text-ui-13 outline-none transition focus-visible:ring-2 focus-visible:ring-ring",
            choosing
              ? "shrink-0 bg-foreground pr-3 pl-3.5 text-background hover:opacity-90"
              : "shrink px-3 text-black hover:bg-wash-8 aria-expanded:bg-wash-8 max-sm:max-w-28 dark:text-foreground",
          )}
        >
          {model?.kind === "loaded" && (
            <HugeiconsIcon icon={CheckmarkCircle02Icon} strokeWidth={1.75} className="size-3.5 shrink-0 text-emerald-500 max-sm:hidden" />
          )}
          {model?.kind === "connected" && (
            <ApiProviderLogo providerType={model.source.provider_type} providerId={model.source.provider_id} className="size-3.5 shrink-0" />
          )}
          <span className="translate-y-px truncate font-heading font-medium leading-tight">
            {model?.label ?? (known ? t("imageEdit.pickModel") : t("imageEdit.model"))}
          </span>
          {!model && (
            <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={1.75} className="size-4 shrink-0" />
          )}
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" side="top" sideOffset={8} className={cn("unsloth-plus-menu sidebar-row-menu", choosing && groups.length === 0 ? "w-80" : "w-max min-w-72 max-w-[min(24rem,calc(100vw-1rem))]")} onKeyDownCapture={ignoreEarly} onClickCapture={ignoreEarly}>
        <DropdownMenuRadioGroup value={model?.id ?? ""} onValueChange={onPick}>
          {groups.map((group) => (
            <div key={group.label}>
              <DropdownMenuLabel className="flex items-center gap-1.5 text-xs font-normal text-muted-foreground">
                <HugeiconsIcon icon={group.icon} strokeWidth={1.75} className="size-3.5 shrink-0" />
                {group.label}
              </DropdownMenuLabel>
              {group.rows.map((option) => (
                <DropdownMenuRadioItem key={option.id} value={option.id}>
                  {option.kind === "connected" && (
                    <ApiProviderLogo providerType={option.source.provider_type} providerId={option.source.provider_id} className="size-3.5 shrink-0" />
                  )}
                  <span className="min-w-0 flex-1 truncate">{option.label}</span>
                  {option.detail && <span className="shrink-0 text-xs text-muted-foreground">{option.detail}</span>}
                </DropdownMenuRadioItem>
              ))}
            </div>
          ))}
        </DropdownMenuRadioGroup>
        {groups.length === 0 &&
          (known ? (
            <EditModelOffers title={needs ?? t("imageEdit.noModels")} models={models} onGet={onGet} />
          ) : (
            <p className="px-3 py-2 text-sm text-muted-foreground">{t("common.loading")}</p>
          ))}
        {groups.length > 0 && known && <EditModelOffers title={null} models={models} onGet={onGet} />}
        {onOpenEditor && groups.length === 0 && known && (
          <DropdownMenuItem onClick={onOpenEditor} className="justify-center text-ui-12! text-muted-foreground!">
            {t("imageEdit.moreModels")}
          </DropdownMenuItem>
        )}
        {onOpenEditor && !(groups.length === 0 && known) && (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuItem onClick={onOpenEditor}>
              <HugeiconsIcon icon={ImageIcon} strokeWidth={1.75} className="size-icon" />
              {t("imageEdit.moreModels")}
            </DropdownMenuItem>
          </>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function ShapeRow() {
  const shape = useEditSession((state) => state.shape);
  const row = useRef<HTMLDivElement>(null);
  const measure = useEdgeFades(row, shape);
  return (
    <div ref={row} onScroll={measure} className="edge-fade-scroll flex min-w-0 items-center overflow-x-auto">
      {SHAPES.map(({ id, ratio }) => (
        <button
          key={id}
          type="button"
          aria-pressed={shape === id}
          onClick={() => useEditSession.getState().set({ shape: id, center: { x: 0.5, y: 0.5 } })}
          className="flex h-9 shrink-0 cursor-pointer items-center gap-1.5 rounded-xl px-2 text-sm tabular-nums text-foreground/80 outline-none transition-colors hover:bg-wash-8 focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring aria-pressed:bg-wash-12 aria-pressed:text-foreground"
        >
          <span
            aria-hidden="true"
            className="rounded-[3px] border-[1.5px] border-current max-sm:hidden"
            style={{ width: ratio >= 1 ? 14 : 14 * ratio, height: ratio >= 1 ? 14 / ratio : 14 }}
          />
          {id}
        </button>
      ))}
    </div>
  );
}

export default function ImageEditBar({
  itemKey,
  title,
  editor,
  draftRef,
  onOpenEditor,
  className,
  style,
}: {
  itemKey: string;
  title: string;
  editor: ViewerEditor;
  draftRef: RefObject<ViewerEditDraft | null>;
  onOpenEditor?: () => void;
  className?: string;
  style?: CSSProperties;
}) {
  const t = useT();
  const session = useEditSession();
  const { mode, marks, erased, pins, color, shape, extend, set, clear, leaveTool } = session;
  const job = useEditJob((state) => state.job);
  const { models, model, known, gone, pick } = useEditModels(job !== null);
  const [text, setText] = useState("");
  const [references, setReferences] = useState<{ id: number; url: string }[]>([]);
  const urls = useMemo(() => references.map(({ url }) => url), [references]);
  const download = useEditDownload((state) => state.now);
  const [modelsOpen, setModelsOpen] = useState(false);
  const [waiting, setWaiting] = useState<{ needs: string; run: (model: EditModel) => void } | null>(null);
  // For the rule in index.css; :has() on the body would restyle a whole chat behind the viewer.
  useEffect(() => {
    document.body.toggleAttribute("data-edit-bar-open", true);
    return () => document.body.removeAttribute("data-edit-bar-open");
  }, []);

  const runWaiting = useEffectEvent((chosen: EditModel) => {
    if (!waiting || !modelsOpen) return;
    setWaiting(null);
    setModelsOpen(false);
    waiting.run(chosen);
  });
  useEffect(() => {
    if (model && model.kind !== "arriving") runWaiting(model);
  }, [model]);
  const pickModel = (id: string) => {
    pick(id);
    const chosen = models.find((option) => option.id === id);
    if (chosen) runWaiting(chosen);
  };
  const withModel = (needs: string, run: (model: EditModel) => void) => {
    if (model) {
      run(model);
      return;
    }
    if (gone) toast.info(t("imageEdit.pickGone", { model: gone }));
    setWaiting({ needs, run });
    setModelsOpen(true);
  };
  const openModels = (open: boolean) => {
    if (open) setWaiting(null);
    setModelsOpen(open);
  };
  const getModel = (offer: EditModelOffer) => {
    const arriving = fetchEditModel(offer);
    waiting?.run(arriving);
  };
  const [preparing, setPreparing] = useState(false);
  const field = useRef<HTMLTextAreaElement>(null);
  const files = useRef<HTMLInputElement>(null);
  const nextReference = useRef(0);
  const busy = job !== null || preparing;
  const name = title.replace(/\.(png|jpe?g|webp|gif|bmp|avif)$/i, "");

  const latest = useRef(editor);
  useEffect(() => {
    latest.current = editor;
  });
  useEffect(() => {
    clear();
    const leave = setEditHost({ key: itemKey, onEdited: (...edited) => latest.current.onEdited(...edited) });
    return () => {
      leave();
      clear();
    };
  }, [itemKey, clear]);

  const toolbar = useRef<HTMLDivElement>(null);
  const [moved, setMoved] = useState({ x: 0, y: 0 });
  const grab = useRef<{ x: number; y: number; moved: { x: number; y: number }; rect: DOMRect } | null>(null);

  const attempt = async (run: (ready: () => void) => Promise<unknown>) => {
    setPreparing(true);
    const release = holdMessage(itemKey);
    try {
      await run(() => {
        setPreparing(false);
        release(true);
      });
      release(true);
    } catch (error) {
      release(false);
      toast.error(t("imageEdit.failed"), { description: error instanceof Error ? error.message : undefined, duration: 20_000 });
    } finally {
      setPreparing(false);
    }
  };
  const { galleryId, temporaryChat } = editor;
  const read = async (): Promise<{ picture: HTMLCanvasElement; from: EditSource }> => {
    const blob = await editor.read();
    const picture = await openPicture(blob);
    return { picture, from: { galleryId, temporaryChat, original: galleryId ? undefined : await originalUrl(blob, picture) } };
  };
  const keep = async (canvas: HTMLCanvasElement, workflow: "erase" | "cutout" | "resize" | "markup", from: EditSource) => {
    let png: Promise<Blob> | undefined;
    const picture = (type: string) => type === "image/png" ? (png ??= toBlob(canvas, type)) : toBlob(canvas, type);
    const placed = await placeEdit(itemKey, { picture, cutout: workflow === "cutout" });
    const image = await blobToDataUrl(await picture("image/png"));
    return keepCopy(itemKey, { image, workflow, prompt: name, from }, placed);
  };
  const shownKey = useRef<string | null>(null);
  useEffect(() => {
    shownKey.current = itemKey;
    return () => {
      shownKey.current = null;
    };
  }, [itemKey]);
  const stillHere = () => shownKey.current === itemKey;

  const written = useMemo(() => pins.filter((pin) => pin.text.trim()), [pins]);
  const ready = text.trim() !== "" || written.length > 0;
  const editTitle = useMemo(
    () => [text.trim(), ...written.map((pin) => pin.text.trim())].filter(Boolean).join(", "),
    [text, written],
  );
  const prepareMarks = useMemo(() => {
    if (!ready || (!marks.length && !written.length)) return;
    return async (picture: HTMLCanvasElement) => ({
      marked: await toDataUrl(withMarks(picture, marks, written)),
      instruction: describePrompt(text, { drawn: marks.length > 0, pins: written }),
      title: editTitle,
    });
  }, [ready, marks, written, text, editTitle]);
  useImperativeHandle(draftRef, () => {
    const draft: ViewerEditDraft = {
      prompt: written.length ? editTitle : text,
      references: urls,
      current: () => draftRef.current === draft,
      prepare: prepareMarks && (async (blob) => prepareMarks(onWhite(await openPicture(blob)))),
    };
    return draft;
  }, [itemKey, draftRef, text, editTitle, written.length, urls, prepareMarks]);
  const describe = () => {
    if (busy) return;
    if (!ready) {
      if (marks.length > 0) toast.info(t("imageEdit.sayWhat"));
      field.current?.focus();
      return;
    }
    withModel(t("imageEdit.runsWhenReady"), sendWith);
  };
  const sendWith = (model: EditModel) => {
    void attempt(async (ready) => {
      if (model.kind !== "arriving") checkReferences(model, urls.length);
      const { picture: source, from } = await read();
      // Marks stay on white: the server compares with the original on white to take copied ones out.
      const picture = prepareMarks ? onWhite(source) : flattened(source);
      const notes = await prepareMarks?.(picture);
      const image = notes?.marked ?? await toDataUrl(picture);
      if (stillHere()) set({ mode: null, openPin: null });
      ready();
      const done = await startEdit({
        key: itemKey,
        tool: "describe",
        model,
        request: (target) =>
          editRequest(target, {
            prompt: notes?.instruction ?? text.trim(),
            title: notes?.title ?? text.trim(),
            image,
            width: picture.width,
            height: picture.height,
            references: urls,
            from: notes ? from : { ...from, original: undefined },
            marked: Boolean(notes),
          }),
      });
      if (!done) return;
      setText("");
      setReferences([]);
    });
  };

  const finishWith = (source: HTMLCanvasElement, from: EditSource, step: UnfinishedEdit["step"]) => ({
    run: (made: GalleryImage, goOn: () => void) => lastStep(made, source, { name, step }, from, goOn),
    later: { name, step, from: { galleryId, temporaryChat } },
  });

  const erase = () => {
    if (busy || erased.length === 0) return;
    withModel(t("imageEdit.runsWhenReady"), eraseWith);
  };
  const eraseWith = (model: EditModel) => {
    void attempt(async (ready) => {
      const { picture: source, from } = await read();
      const cleared = clearedFrom(source, erased);
      if (cleared) {
        if ((await keep(cleared, "erase", from)) && stillHere()) set({ mode: null, erased: [] });
        return;
      }
      const picture = flattened(source);
      const key = keyColorFor(pixelsOf(picture));
      const image = await toDataUrl(paintedOver(picture, erased, key));
      if (stillHere()) set({ mode: null });
      ready();
      const done = await startEdit({
        key: itemKey,
        tool: "erase",
        model,
        request: (target) =>
          editRequest(target, { prompt: erasePrompt(key), title: name, image, width: picture.width, height: picture.height, from }),
        finish: finishWith(source, from, { tool: "erase", strokes: erased }),
      });
      if (!done && stillHere()) set({ mode: "erase" });
    });
  };

  const cutout = () => {
    if (busy) return;
    void attempt(async () => {
      const { picture, from } = await read();
      if (hasTransparency(picture)) {
        toast.info(t("imageEdit.alreadyClear"));
        return;
      }
      const flat = cutFlatBackground(picture);
      if (flat) {
        await keep(flat, "cutout", from);
        return;
      }
      withModel(t("imageEdit.toolNeedsModel", { tool: t("imageEdit.removeBackground") }), (model) => void cutWith(model, picture, from));
    });
  };
  const cutWith = (model: EditModel, picture: HTMLCanvasElement, from: EditSource) =>
    attempt(async (ready) => {
      const key = keyColorFor(pixelsOf(picture));
      const image = await toDataUrl(picture);
      ready();
      await startEdit({
        key: itemKey,
        tool: "cutout",
        model,
        request: (target) =>
          editRequest(target, { prompt: cutoutPrompt(key), title: name, image, width: picture.width, height: picture.height, from }),
        finish: finishWith(picture, from, { tool: "cutout", color: KEY_COLORS.indexOf(key) }),
      });
    });

  const reshape = () => {
    if (busy) return;
    if (extend) withModel(t("imageEdit.runsWhenReady"), reshapeWith);
    else reshapeWith(null);
  };
  const reshapeWith = (model: EditModel | null) => {
    void attempt(async (ready) => {
      const { picture, from } = await read();
      const ratio = shapeRatio(shape);
      const crop = model ? null : await croppedPicture(await editor.read(), ratio, useEditSession.getState().center);
      if (crop) {
        await keep(crop, "resize", from);
        return;
      }
      if (!model || hasShape(picture.width, picture.height, ratio)) {
        toast.info(t("imageEdit.alreadyShape", { shape }));
        return;
      }
      const box = grownBox(picture.width, picture.height, ratio);
      const larger = grown(flattened(picture), box);
      const image = await toDataUrl(larger);
      if (stillHere()) set({ mode: null });
      ready();
      const done = await startEdit({
        key: itemKey,
        tool: "extend",
        model,
        canvas: { ...box, of: { width: picture.width, height: picture.height } },
        request: (target) =>
          editRequest(target, { prompt: extendPrompt(), title: name, image, width: larger.width, height: larger.height, from }),
        finish: finishWith(picture, from, { tool: "extend", box }),
        again: () => stillHere() && reshapeWith(model),
      });
      if (!done && stillHere()) set({ mode: "resize" });
    });
  };

  const saveMarkup = () =>
    void attempt(async () => {
      const { picture, from } = await read();
      await keep(withMarks(picture, marks, written), "markup", from);
    });

  const addReferences = async (picked: Iterable<File>) => {
    const room = maxReferences(model) - references.length;
    const images = [...picked].filter((file) => file.type.startsWith("image/"));
    if (images.length > room) toast.info(t("imageEdit.referenceLimit", { count: maxReferences(model) }));
    for (const file of images.slice(0, Math.max(0, room))) {
      try {
        const picture = flattened(await openPicture(file));
        const scale = Math.min(1, REFERENCE_SIDE / Math.max(picture.width, picture.height));
        const small = document.createElement("canvas");
        small.width = Math.round(picture.width * scale);
        small.height = Math.round(picture.height * scale);
        small.getContext("2d")?.drawImage(picture, 0, 0, small.width, small.height);
        const url = small.toDataURL("image/jpeg", 0.92);
        nextReference.current += 1;
        const id = nextReference.current;
        setReferences((current) => [...current, { id, url }]);
      } catch {
        toast.error(t("imageEdit.referenceFailed", { name: file.name }));
      }
    }
  };

  const openTool = (id: EditMode | "cutout") => {
    if (id === "cutout") {
      cutout();
      return;
    }
    const open = () => set({ mode: id, openPin: null, ...(BRUSH[id] ? { thickness: BRUSH[id] } : {}) });
    if (id === "erase" || id === "comment") withModel(t("imageEdit.toolNeedsModel", { tool: t(`imageEdit.${id}`) }), open);
    else open();
  };

  const undo = mode === "erase" ? erased : marks;
  const undoLast = () => set(mode === "erase" ? { erased: erased.slice(0, -1) } : { marks: marks.slice(0, -1) });

  const tools = mode ? (
    <>
      {mode === "markup" && (
        <>
          <div role="group" aria-label={t("imageEdit.color")} className="flex items-center gap-1 pl-1.5">
            {ANNOTATION_COLORS.map(({ name, value }) => (
              <button
                key={value}
                type="button"
                aria-pressed={color === value}
                aria-label={name}
                title={name}
                onClick={() => set({ color: value })}
                className="flex size-7 cursor-pointer items-center justify-center rounded-full outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <span
                  className={cn("size-4.5 rounded-full transition-shadow", color === value && "ring-2 ring-foreground ring-offset-2 ring-offset-card")}
                  style={{ background: value }}
                />
              </button>
            ))}
          </div>
          <Divider />
        </>
      )}
      {mode === "comment" && <p className="px-2.5 text-sm text-foreground/80">{t("imageEdit.commentHint")}</p>}
      {mode === "resize" ? (
        <>
          <ShapeRow />
          <Divider />
          <div role="group" aria-label={t("imageEdit.resizeHow")} className="flex shrink-0 rounded-xl bg-wash-8 p-0.5">
            {([false, true] as const).map((grow) => (
              <button
                key={String(grow)}
                type="button"
                aria-pressed={extend === grow}
                title={t(grow ? "imageEdit.extendHint" : "imageEdit.cropHint")}
                onClick={() =>
                  grow ? withModel(t("imageEdit.toolNeedsModel", { tool: t("imageEdit.extend") }), () => set({ extend: true })) : set({ extend: false })
                }
                className="h-8 cursor-pointer rounded-[0.6rem] px-2.5 text-sm text-foreground/70 outline-none focus-visible:ring-2 focus-visible:ring-ring aria-pressed:bg-wash-12 aria-pressed:text-foreground"
              >
                {t(grow ? "imageEdit.extend" : "imageEdit.crop")}
              </button>
            ))}
          </div>
        </>
      ) : null}
      {(mode === "markup" || mode === "erase") && (
        <>
          <BrushSize />
          <ToolButton icon={Undo03Icon} label={t("imageEdit.undo")} disabled={undo.length === 0} onClick={undoLast} />
        </>
      )}
      {mode !== "resize" && (
        <ToolButton
          icon={TrashIcon}
          label={t("imageEdit.clear")}
          className={mode === "markup" ? "max-sm:hidden" : undefined}
          disabled={(mode === "comment" ? pins : undo).length === 0}
          onClick={() => set(mode === "comment" ? { pins: [], openPin: null } : mode === "erase" ? { erased: [] } : { marks: [] })}
        />
      )}
      <Divider />
      {mode === "markup" && (
        <Button size="sm" variant="ghost" disabled={busy || marks.length === 0} onClick={saveMarkup}>
          <span className="max-sm:hidden">{t("imageEdit.saveCopy")}</span>
          <span className="sm:hidden">{t("common.save")}</span>
        </Button>
      )}
      {mode === "erase" && (
        <Button size="sm" variant="dark" disabled={busy || erased.length === 0} onClick={erase}>
          {t("imageEdit.erase")}
        </Button>
      )}
      {mode === "resize" && (
        <Button size="sm" variant="dark" disabled={busy} onClick={reshape}>
          {t("imageEdit.apply")}
        </Button>
      )}
      <ToolButton icon={Cancel01Icon} label={t("imageEdit.closeTool")} onClick={leaveTool} />
    </>
  ) : (
    <>
      {TOOLS.map(({ id, label, icon }) => (
        <ToolButton key={id} icon={icon} label={t(label)} disabled={busy} onClick={() => openTool(id)}>
          <span className="whitespace-nowrap max-[859px]:hidden">{t(label)}</span>
        </ToolButton>
      ))}
      {editor.before && (
        <>
          <Divider />
          <button
            type="button"
            aria-label={t("imageEdit.holdOriginal")}
            title={t("imageEdit.holdOriginal")}
            onPointerDown={() => set({ peek: true })}
            onPointerUp={() => set({ peek: false })}
            onPointerLeave={() => set({ peek: false })}
            onKeyDown={(event) => (event.key === " " || event.key === "Enter") && set({ peek: true })}
            onKeyUp={() => set({ peek: false })}
            onBlur={() => set({ peek: false })}
            className="flex size-9 shrink-0 cursor-pointer items-center justify-center rounded-xl text-foreground/80 outline-none hover:bg-wash-8 focus-visible:ring-2 focus-visible:ring-ring"
          >
            <HugeiconsIcon icon={ViewIcon} strokeWidth={1.75} className="size-4.5" />
          </button>
        </>
      )}
    </>
  );

  const roomForReferences = maxReferences(model) > 0;
  return (
    <div
      data-edit-bar=""
      style={style}
      className={cn("pointer-events-none absolute inset-x-0 z-20 mx-auto flex max-w-172 flex-col items-center gap-2.5 px-3", className)}
    >
      <ClearCornerCards of="[data-edit-bar]" />
      {!job && (
        <div
          ref={toolbar}
          role="toolbar"
          aria-label={t("imageEdit.tools")}
          className={cn("pointer-events-auto flex max-w-full items-center rounded-2xl p-1 md:max-w-none", SURFACE)}
          style={{ transform: `translate(${moved.x}px, ${moved.y}px)` }}
        >
          <span
            aria-hidden="true"
            className="flex h-9 w-6 shrink-0 cursor-grab touch-none items-center justify-center text-muted-foreground active:cursor-grabbing max-sm:hidden"
            onPointerDown={(event) => {
              if (event.button !== 0 || !toolbar.current) return;
              event.currentTarget.setPointerCapture(event.pointerId);
              grab.current = { x: event.clientX, y: event.clientY, moved, rect: toolbar.current.getBoundingClientRect() };
            }}
            onPointerMove={(event) => {
              const held = grab.current;
              if (!held) return;
              const within = (delta: number, start: number, end: number, room: number) =>
                Math.min(room - 8 - end, Math.max(8 - start, delta));
              setMoved({
                x: held.moved.x + within(event.clientX - held.x, held.rect.left, held.rect.right, window.innerWidth),
                y: held.moved.y + within(event.clientY - held.y, held.rect.top, held.rect.bottom, window.innerHeight),
              });
            }}
            onPointerUp={() => {
              grab.current = null;
            }}
            onPointerCancel={() => {
              grab.current = null;
            }}
            onDoubleClick={() => setMoved({ x: 0, y: 0 })}
          >
            <HugeiconsIcon icon={DragDropVerticalIcon} strokeWidth={2} className="size-4" />
          </span>
          {tools}
        </div>
      )}
      {job ? (
        <JobStatus job={job} elsewhere={job.key !== itemKey} />
      ) : (
        <form
          onSubmit={(event) => {
            event.preventDefault();
            describe();
          }}
          className={cn("pointer-events-auto flex w-full flex-col rounded-[1.625rem]", SURFACE)}
        >
          {download && <DownloadStatus download={download} />}
          {references.length > 0 && (
            <div className="flex gap-2 overflow-x-auto px-4 pt-3">
              {references.map((reference, at) => (
                <div key={reference.id} className="relative shrink-0">
                  <img src={reference.url} alt={t("imageEdit.reference", { number: at + 2 })} className="size-12 rounded-lg object-cover" />
                  <button
                    type="button"
                    aria-label={t("imageEdit.removeReference", { number: at + 2 })}
                    onClick={() => setReferences((current) => current.filter((other) => other.id !== reference.id))}
                    className="absolute -top-1.5 -right-1.5 flex size-5 cursor-pointer items-center justify-center rounded-full bg-foreground text-background outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2.5} className="size-3" />
                  </button>
                </div>
              ))}
            </div>
          )}
          <div className="flex items-end gap-1 p-2">
            <input
              ref={files}
              type="file"
              accept="image/*"
              multiple={true}
              className="hidden"
              onChange={(event) => {
                const picked = [...(event.target.files ?? [])];
                event.target.value = "";
                void addReferences(picked);
              }}
            />
            <button
              type="button"
              aria-label={t("imageEdit.addReference")}
              title={t(roomForReferences || !model ? "imageEdit.addReference" : "imageEdit.noReferences")}
              disabled={!roomForReferences}
              onClick={() => files.current?.click()}
              className="unsloth-composer-plus outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <HugeiconsIcon icon={PlusSignIcon} className="size-[calc(22px*var(--ui-space-scale,1))] stroke-[1.75px]" />
            </button>
            <textarea
              dir="auto"
              ref={field}
              rows={1}
              value={text}
              maxLength={4000}
              aria-label={t("imageEdit.describe")}
              placeholder={t(marks.length > 0 ? "imageEdit.describeMarks" : written.length > 0 ? "imageEdit.describeMore" : "imageEdit.describe")}
              onChange={(event) => setText(event.target.value)}
              onPaste={(event) => {
                const pasted = [...event.clipboardData.files].filter((file) => file.type.startsWith("image/"));
                if (pasted.length === 0 || !roomForReferences) return;
                event.preventDefault();
                void addReferences(pasted);
              }}
              onKeyDown={(event) => {
                if (submitsOnEnter(event)) describe();
              }}
              className="field-sizing-content max-h-40 min-h-9 min-w-0 flex-1 resize-none bg-transparent px-1.5 py-2 text-sm leading-5 outline-none placeholder:text-muted-foreground"
            />
            <ModelMenu
              models={models}
              model={model}
              known={known}
              needs={waiting?.needs ?? null}
              onGet={getModel}
              onPick={pickModel}
              onOpenEditor={onOpenEditor}
              open={modelsOpen}
              onOpenChange={openModels}
            />
            <Button
              type="submit"
              variant="primary"
              size="icon"
              className="size-9 rounded-full"
              aria-label={t("imageEdit.send")}
              title={model?.kind === "downloaded" ? t("imageEdit.sendLoads", { model: model.label }) : t("imageEdit.send")}
              disabled={busy || !ready}
            >
              {preparing ? <Spinner className="size-4" /> : <ArrowUpIcon className="unsloth-send-icon size-[calc(21px*var(--ui-space-scale,1))] stroke-2" />}
            </Button>
          </div>
        </form>
      )}
    </div>
  );
}
