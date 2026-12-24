// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MULTILINGUAL_EMBEDDING_MODEL } from "../lib/switch-embedding-model";
import { useEmbeddingDownloadSizes } from "../lib/use-embedding-download-sizes";
import { Input } from "@/components/ui/input";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { Spinner } from "@/components/ui/spinner";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { formatBytes, useHubModelSearch } from "@/features/hub";
import { useDebouncedValue, useWheelScrollRef } from "@/hooks";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import {
  CheckmarkCircle02Icon,
  PinIcon,
  RemoveCircleIcon,
  Search01Icon,
} from "@hugeicons/core-free-icons";
import { PinSolidIcon } from "@/lib/hugeicons-derived";
import { HugeiconsIcon } from "@hugeicons/react";
import type { PipelineType } from "@huggingface/hub";
import { type ReactElement, useMemo, useState } from "react";

// Matches the backend's is_embedding_model signals.
const EMBEDDING_TASKS: readonly PipelineType[] = [
  "sentence-similarity",
  "feature-extraction",
];
/** Listed first on the empty search, ahead of unsloth's embedders by downloads, where a new
 *  release would sit at the bottom. The older embeddinggemma-300m follows it from the listing. */
const PINNED_EMBEDDING_MODELS: readonly string[] = [MULTILINGUAL_EMBEDDING_MODEL];
type EmbeddingModelPickerProps = {
  value: string;
  /** Fires once, on a pick; typing is a search. */
  onSelect: (model: string) => void;
  defaultModel?: string;
  cachedModels?: ReadonlySet<string>;
  /** Models pinned to the RAG menu; each row toggles its own pin. */
  pinnedModels?: readonly string[];
  onTogglePin?: (model: string) => void;
  accessToken?: string;
  disabled?: boolean;
  busy?: boolean;
  /** The selected model is in memory: green tick on the trigger. */
  loaded?: boolean;
  /** Something is resident; set to offer eject on trigger hover, as the chat model picker does. */
  onEject?: () => void;
  className?: string;
};

/** Repo ids an on-device copy can be filed under: llama-server opens the `-GGUF` companion and
 * a slashless alias resolves under `sentence-transformers/`. */
export function cachedRepoCandidates(model: string): string[] {
  const id = model.trim();
  if (!id) return [];
  const candidates = [id, `${id}-GGUF`];
  if (!id.includes("/")) candidates.push(`sentence-transformers/${id}`);
  // Mirrors the backend's _QUANT_SUFFIX_RE: an unquantized re-upload's GGUF sits on the base name.
  const slash = id.lastIndexOf("/");
  const owner = slash === -1 ? "" : id.slice(0, slash + 1);
  const name = id.slice(slash + 1);
  const base = name.replace(/(?:-qat)?(?:-q\d+_\d+[a-z]*)?-unquantized$/i, "");
  if (base !== name) candidates.push(`${owner}${base}-GGUF`);
  return candidates;
}

function isOnDevice(
  cached: ReadonlySet<string> | undefined,
  model: string,
): boolean {
  if (!cached) return false;
  return cachedRepoCandidates(model).some((repo) => cached.has(repo));
}

export function EmbeddingModelPicker({
  value,
  onSelect,
  defaultModel,
  cachedModels,
  pinnedModels,
  onTogglePin,
  accessToken,
  disabled,
  busy,
  loaded,
  onEject,
  className,
}: EmbeddingModelPickerProps): ReactElement {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const resultsRef = useWheelScrollRef<HTMLDivElement>();
  const debouncedQuery = useDebouncedValue(query.trim());

  const { results, isLoading } = useHubModelSearch(debouncedQuery, {
    task: EMBEDDING_TASKS,
    accessToken,
    excludeGguf: true,
    enabled: open && !disabled,
    ownerScope: debouncedQuery ? "all" : "unsloth",
    priorityIds: PINNED_EMBEDDING_MODELS,
  });

  const items = useMemo(() => {
    const rows = results.map((result) => ({
      id: result.id,
      sizeBytes: result.estimatedSizeBytes ?? result.curatedSizeBytes ?? null,
    }));
    // Keep the saved model reachable when the listing drops it.
    const selected = value.trim();
    if (selected && !rows.some((row) => row.id === selected)) {
      rows.push({ id: selected, sizeBytes: null });
    }
    // The empty search is scoped to `unsloth`, so a private or local default needs its own row.
    const fallback = defaultModel?.trim();
    if (fallback && !rows.some((row) => row.id === fallback)) {
      rows.push({ id: fallback, sizeBytes: null });
    }
    // Pinned models stay listed, so they can be unpinned here.
    for (const pin of pinnedModels ?? []) {
      if (!rows.some((row) => row.id === pin)) rows.push({ id: pin, sizeBytes: null });
    }
    return rows;
  }, [results, value, defaultModel, pinnedModels]);

  const downloadSizes = useEmbeddingDownloadSizes(items, open && !disabled, accessToken);

  const pick = (model: string) => {
    setOpen(false);
    setQuery("");
    // Reselecting is a retry: a transfer may have been cancelled or evicted.
    onSelect(model);
  };

  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        if (disabled || busy) return;
        setOpen(next);
        if (!next) setQuery("");
      }}
    >
      <PopoverTrigger asChild={true}>
        <button
          type="button"
          data-testid="embedding-model-trigger"
          aria-label={t("settings.general.rag.embeddingModel")}
          disabled={disabled || busy}
          className={`group/trigger border-border bg-background hover:bg-accent/50 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] focus-visible:border-ring flex h-control w-full cursor-pointer items-center justify-between gap-1.5 rounded-full border pr-3.5 font-mono text-ui-11 outline-none transition-colors disabled:cursor-not-allowed disabled:opacity-60 ${onEject ? "pl-2.5" : "pl-3.5"} ${className ?? ""}`}
        >
          {onEject ? (
            // As on the chat model picker: tick at rest, eject on hover. Keyboard and screen reader
            // users get the Eject button at the foot of the list; a button can't nest in the trigger.
            <Tooltip>
              <TooltipTrigger asChild={true}>
                <span
                  aria-hidden={true}
                  data-eject-hit={true}
                  onPointerDown={(event) => event.stopPropagation()}
                  onClick={(event) => {
                    event.stopPropagation();
                    onEject();
                  }}
                  className="-my-1 flex size-5 shrink-0 cursor-pointer items-center justify-center rounded-full transition-colors hover:bg-[rgb(0_0_0_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] [@media(hover:none)]:pointer-events-none"
                >
                  <HugeiconsIcon
                    icon={loaded ? CheckmarkCircle02Icon : RemoveCircleIcon}
                    strokeWidth={1.75}
                    className={`size-3.5 group-hover/trigger:hidden ${loaded ? "text-emerald-500" : "text-muted-foreground"}`}
                  />
                  <HugeiconsIcon
                    icon={RemoveCircleIcon}
                    strokeWidth={1.75}
                    className="hidden size-3.5 text-red-500 group-hover/trigger:block"
                  />
                </span>
              </TooltipTrigger>
              <TooltipContent side="top">{t("settings.general.rag.ejectModel")}</TooltipContent>
            </Tooltip>
          ) : null}
          <span className="min-w-0 flex-1 truncate text-left">{value}</span>
          {busy ? (
            <Spinner className="size-3.5 shrink-0" />
          ) : (
            <HugeiconsIcon
              icon={ChevronDownStandardIcon}
              strokeWidth={2}
              className="text-muted-foreground pointer-events-none size-4 shrink-0"
            />
          )}
        </button>
      </PopoverTrigger>
      <PopoverContent align="end" sideOffset={4} className="w-[calc(26rem*var(--ui-space-scale,1))] max-w-[calc(100vw-1rem*var(--ui-space-scale,1))] gap-0 p-0">
        <div className="relative p-1.5 pb-0.5">
          <HugeiconsIcon
            icon={Search01Icon}
            strokeWidth={2}
            className="text-muted-foreground pointer-events-none absolute top-[calc(50%+2px)] left-4 size-3.5 -translate-y-1/2"
          />
          <Input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            data-testid="embedding-model-search"
            placeholder={t("settings.general.rag.searchPlaceholder")}
            className="h-8 pl-8 text-sm"
            autoFocus={true}
            onKeyDown={(event) => {
              if (event.key !== "Enter") return;
              event.preventDefault();
              // The backend can recognize slashless relative paths such as "embedder".
              const typed = query.trim();
              if (typed) {
                pick(typed);
              } else if (items.length > 0) {
                pick(items[0].id);
              }
            }}
          />
        </div>
        <div
          ref={resultsRef}
          data-testid="embedding-model-results"
          className="max-h-64 overflow-y-auto p-1"
        >
          {isLoading && debouncedQuery ? (
            <div className="flex items-center gap-2 px-3 py-3 text-xs text-muted-foreground">
              <Spinner className="size-3.5" />
              {t("settings.general.rag.searching")}
            </div>
          ) : items.length === 0 ? (
            <div className="px-3 py-3 text-xs text-muted-foreground">
              {t("settings.general.rag.noResults")}
            </div>
          ) : (
            items.map((item) => {
              const pinned = pinnedModels?.includes(item.id) ?? false;
              const sizeBytes = downloadSizes.get(item.id);
              return (
                <div
                  key={item.id}
                  className={`group/row flex items-center rounded-full transition-colors hover:bg-muted ${
                    item.id === value ? "bg-accent font-medium" : ""
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => pick(item.id)}
                    aria-selected={item.id === value}
                    className="flex min-w-0 flex-1 items-center justify-between gap-3 rounded-full py-1.5 pl-2.5 text-left"
                  >
                    <span className="flex min-w-0 flex-1 items-center gap-1.5">
                      {/* Same green dot the Hub marks an on-device row with. */}
                      {isOnDevice(cachedModels, item.id) ? (
                        <span
                          // A bare span is generic, and ARIA-in-HTML forbids naming
                          // one, so Safari and Firefox drop the label and the dot goes
                          // unannounced. Same role the Hub's own on-device dot carries.
                          role="img"
                          aria-label={t("settings.general.rag.onDevice")}
                          className="size-[calc(5px*var(--ui-space-scale,1))] shrink-0 rounded-full bg-status-success"
                        />
                      ) : null}
                      <span className={`${item.id === MULTILINGUAL_EMBEDDING_MODEL ? "shrink-0" : "truncate"} font-mono text-ui-11`}>
                        {item.id}
                      </span>
                      {item.id === MULTILINGUAL_EMBEDDING_MODEL && item.id !== defaultModel ? (
                        <span className="truncate rounded-full bg-muted-foreground/12 px-1.5 py-px text-ui-9 font-medium text-muted-foreground">
                          {t("settings.general.rag.multilingualTag")}
                        </span>
                      ) : null}
                      {item.id === defaultModel ? (
                        <span className="shrink-0 rounded-full bg-emerald-500/12 px-1.5 py-px text-ui-9 font-medium text-emerald-600 dark:bg-emerald-400/15 dark:text-emerald-400">
                          {t("settings.general.rag.recommended")}
                        </span>
                      ) : null}
                    </span>
                    {sizeBytes ? (
                      <span className="shrink-0 text-ui-10 tabular-nums text-muted-foreground">
                        {formatBytes(sizeBytes)}
                      </span>
                    ) : null}
                  </button>
                  {onTogglePin ? (
                    <Tooltip>
                      <TooltipTrigger asChild={true}>
                        <button
                          type="button"
                          onClick={() => onTogglePin(item.id)}
                          aria-pressed={pinned}
                          aria-label={t(
                            pinned ? "settings.general.rag.unpin" : "settings.general.rag.pin",
                          )}
                          className={`mr-1 ml-1 flex size-6 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:text-foreground focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring ${
                            pinned ? "" : "opacity-0 group-hover/row:opacity-100 [@media(hover:none)]:opacity-100"
                          }`}
                        >
                          <HugeiconsIcon
                            icon={pinned ? PinSolidIcon : PinIcon}
                            strokeWidth={1.75}
                            className="size-3.5"
                          />
                        </button>
                      </TooltipTrigger>
                      <TooltipContent side="top">
                        {t(pinned ? "settings.general.rag.unpin" : "settings.general.rag.pin")}
                      </TooltipContent>
                    </Tooltip>
                  ) : (
                    <span className="w-2.5 shrink-0" />
                  )}
                </div>
              );
            })
          )}
        </div>
        {onEject ? (
          <div className="border-t border-border/60 p-1">
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                onEject();
              }}
              className="flex w-full cursor-pointer items-center gap-2 rounded-full px-2.5 py-1.5 text-left text-xs text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:bg-muted focus-visible:text-foreground focus-visible:outline-none"
            >
              <HugeiconsIcon icon={RemoveCircleIcon} strokeWidth={1.75} className="size-3.5" />
              {t("settings.general.rag.ejectModel")}
            </button>
          </div>
        ) : null}
      </PopoverContent>
    </Popover>
  );
}
