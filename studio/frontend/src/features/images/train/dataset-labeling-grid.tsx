// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ChevronDownStandardIcon, ChevronLeftStandardIcon, ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { useCallback, useEffect, useRef, useState } from "react";
import "@/i18n/en/surfaces";
import { useT } from "@/i18n";

import {
  Cancel01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { Textarea } from "@/components/ui/textarea";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import { toast } from "@/lib/toast";

const PAGE_SIZE = 24;

import {
  type DiffusionDatasetImageRecord,
  deleteDiffusionDatasetImage,
  diffusionDatasetImageUrl,
  fetchGalleryObjectUrl,
  imageRecordsOnly,
  listDiffusionDatasetImages,
  setDiffusionDatasetCaption,
} from "../api";

function LabelTile({
  dataset,
  record,
  onSaved,
  onDeleted,
}: {
  dataset: string;
  record: DiffusionDatasetImageRecord;
  onSaved: (rec: DiffusionDatasetImageRecord) => void;
  onDeleted: (filename: string) => void;
}) {
  const t = useT();
  const [thumb, setThumb] = useState<string | null>(null);
  const [caption, setCaption] = useState(record.caption ?? "");
  const [saving, setSaving] = useState(false);
  const [savedTick, setSavedTick] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const persisted = useRef(record.caption ?? "");

  useEffect(() => {
    let url: string | null = null;
    let cancelled = false;
    fetchGalleryObjectUrl(diffusionDatasetImageUrl(dataset, record.filename, 256))
      .then(({ url: u }) => {
        if (cancelled) {
          URL.revokeObjectURL(u);
          return;
        }
        url = u;
        setThumb(u);
      })
      .catch(() => {
        /* a missing thumbnail just leaves the placeholder */
      });
    return () => {
      cancelled = true;
      if (url) URL.revokeObjectURL(url);
    };
  }, [dataset, record.filename]);

  const save = useCallback(async () => {
    const next = caption.trim();
    if (next === persisted.current.trim()) return;
    setSaving(true);
    try {
      const updated = await setDiffusionDatasetCaption(dataset, record.filename, next);
      persisted.current = updated.caption ?? "";
      setCaption(updated.caption ?? "");
      onSaved(updated);
      setSavedTick(true);
      window.setTimeout(() => setSavedTick(false), 1500);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "Failed to save caption");
    } finally {
      setSaving(false);
    }
  }, [caption, dataset, record.filename, onSaved]);

  const remove = useCallback(async () => {
    setDeleting(true);
    try {
      await deleteDiffusionDatasetImage(dataset, record.filename);
      onDeleted(record.filename);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "Failed to delete image");
      setDeleting(false);
    }
  }, [dataset, record.filename, onDeleted]);

  const uncaptioned = caption.trim().length === 0;

  return (
    // Named group: a bare one would also match the scroller and reveal every tile's Remove.
    <div className="group/tile flex flex-col overflow-hidden rounded-lg border border-border transition-colors hover:border-[color-mix(in_oklab,var(--foreground)_calc(20%*var(--contrast-edge-gain,1)),transparent)]">
      <div className="relative aspect-square w-full overflow-hidden bg-muted">
        {thumb ? (
          <img src={thumb} alt={record.filename} className="size-full object-cover" />
        ) : (
          <div className="flex size-full items-center justify-center">
            <Spinner className="size-4 text-muted-foreground" />
          </div>
        )}
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <button
              type="button"
              onClick={remove}
              disabled={deleting}
              aria-label={t("imageTrain.removeImageAria")}
              className="absolute right-1.5 top-1.5 flex size-6 items-center justify-center rounded-full bg-background/85 text-muted-foreground opacity-0 any-pointer-coarse:opacity-100 shadow-sm backdrop-blur-sm transition-opacity hover:bg-background hover:text-destructive focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring group-hover/tile:opacity-100"
            >
              {deleting ? (
                <Spinner className="size-3" />
              ) : (
                <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" />
              )}
            </button>
          </TooltipTrigger>
          <TooltipContent>{t("imageTrain.removeImageFromDataset")}</TooltipContent>
        </Tooltip>
      </div>
      <div className="flex min-w-0 flex-col gap-1.5 p-2">
        {/* Textarea's md:text-sm outsizes a tile, so pin the size at both widths. */}
        <Textarea
          value={caption}
          onChange={(e) => setCaption(e.target.value)}
          onBlur={() => void save()}
          rows={2}
          spellCheck={false}
          placeholder={t("imageTrain.describeImagePlaceholder")}
          className="min-h-[calc(2.75rem*var(--ui-space-scale,1))] rounded-sm px-2 py-1.5 text-ui-11! leading-snug md:text-ui-11!"
          aria-label={t("imageTrain.captionForAria", { filename: record.filename })}
        />
        {/* No leading-none: truncate's overflow would crop the descenders. */}
        <div className="flex min-w-0 items-center gap-1.5 text-ui-10 text-muted-foreground">
          <Tooltip>
            <TooltipTrigger asChild={true}>
              <span className="min-w-0 flex-1 truncate">{record.filename}</span>
            </TooltipTrigger>
            <TooltipContent>{record.filename}</TooltipContent>
          </Tooltip>
          {saving ? (
            <span className="shrink-0 whitespace-nowrap">{t("imageTrain.saving")}</span>
          ) : savedTick ? (
            <span className="shrink-0 whitespace-nowrap text-emerald-600">{t("imageTrain.saved")}</span>
          ) : uncaptioned ? (
            <span className="shrink-0 whitespace-nowrap text-amber-600">{t("imageTrain.noCaption")}</span>
          ) : null}
        </div>
      </div>
    </div>
  );
}

export function DatasetLabelingGrid({
  dataset,
  refreshKey = 0,
  onCountsChanged,
}: {
  dataset: string;
  refreshKey?: number;
  onCountsChanged?: () => void;
}) {
  const t = useT();
  const [records, setRecords] = useState<DiffusionDatasetImageRecord[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [page, setPage] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setRecords(null);
    setError(null);
    setPage(0);
    listDiffusionDatasetImages(dataset)
      .then((r) => {
        if (!cancelled) setRecords(imageRecordsOnly(r.images));
      })
      .catch((e) => {
        if (!cancelled) setError(e instanceof Error ? e.message : "Failed to list images");
      });
    return () => {
      cancelled = true;
    };
  }, [dataset, refreshKey]);

  const onSaved = useCallback(
    (rec: DiffusionDatasetImageRecord) => {
      setRecords((cur) =>
        cur ? cur.map((r) => (r.filename === rec.filename ? rec : r)) : cur,
      );
      onCountsChanged?.();
    },
    [onCountsChanged],
  );

  const onDeleted = useCallback(
    (filename: string) => {
      setRecords((cur) => (cur ? cur.filter((r) => r.filename !== filename) : cur));
      onCountsChanged?.();
    },
    [onCountsChanged],
  );

  if (error) {
    return <p className="text-ui-11 text-destructive">{error}</p>;
  }
  if (records === null) {
    return (
      <div className="flex items-center gap-2 py-4 text-ui-11 text-muted-foreground">
        <Spinner className="size-3.5" /> {t("imageTrain.loadingImages")}
      </div>
    );
  }
  if (records.length === 0) {
    return <p className="text-ui-11 text-muted-foreground">{t("imageTrain.noImagesYet")}</p>;
  }

  const uncaptioned = records.filter((r) => !r.caption || r.caption.trim() === "").length;
  const total = records.length;
  const pageCount = Math.max(1, Math.ceil(total / PAGE_SIZE));
  const clampedPage = Math.min(page, pageCount - 1);
  const start = clampedPage * PAGE_SIZE;
  const pageRecords = records.slice(start, start + PAGE_SIZE);

  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex items-center justify-between gap-2 text-ui-11 text-muted-foreground">
        <span className="min-w-0 truncate">
          {t("imageTrain.exampleImagesCount", { count: total })} ·{" "}
          {uncaptioned > 0 ? t("imageTrain.withoutCaption", { count: uncaptioned }) : t("imageTrain.allCaptioned")}
        </span>
        {pageCount > 1 && (
          <div className="flex shrink-0 items-center gap-1">
            <span className="tabular-nums">
              {t("imageTrain.rangeOfTotal", { start: start + 1, end: Math.min(start + PAGE_SIZE, total), total })}
            </span>
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="size-6"
              disabled={clampedPage === 0}
              onClick={() => setPage((p) => Math.max(0, p - 1))}
              aria-label={t("imageTrain.previousImages")}
            >
              <HugeiconsIcon icon={ChevronLeftStandardIcon} className="size-3.5" />
            </Button>
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="size-6"
              disabled={clampedPage >= pageCount - 1}
              onClick={() => setPage((p) => Math.min(pageCount - 1, p + 1))}
              aria-label={t("imageTrain.nextImages")}
            >
              <HugeiconsIcon icon={ChevronRightStandardIcon} className="size-3.5" />
            </Button>
          </div>
        )}
      </div>
      <div className="hover-scrollbar grid max-h-[calc(420px*var(--ui-space-scale,1))] auto-rows-min grid-cols-2 gap-2.5 overflow-y-auto pb-0.5 pr-1">
        {pageRecords.map((r) => (
          <LabelTile
            key={r.filename}
            dataset={dataset}
            record={r}
            onSaved={onSaved}
            onDeleted={onDeleted}
          />
        ))}
      </div>
    </div>
  );
}

export function LabelingGridToggle({
  count,
  open,
  onToggle,
}: {
  count: number;
  open: boolean;
  onToggle: () => void;
}) {
  const t = useT();
  return (
    <Button
      type="button"
      variant="ghost"
      size="sm"
      className="h-7 w-fit gap-1 px-1.5 text-ui-11 font-medium text-muted-foreground aria-expanded:bg-transparent hover:bg-transparent hover:text-foreground dark:hover:bg-transparent"
      onClick={onToggle}
      aria-expanded={open}
    >
      {open ? t("imageTrain.hideCaptions") : t("imageTrain.reviewCaptions", { count })}
      <HugeiconsIcon icon={ChevronDownStandardIcon} className={cn("size-3.5 transition-transform", open && "rotate-180")} />
    </Button>
  );
}
