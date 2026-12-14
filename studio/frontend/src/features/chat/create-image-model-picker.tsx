// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  PlusItemText,
  afterPlusPanelCloses,
} from "@/components/assistant-ui/plus-menu-parts";
import {
  DropdownMenuItem,
  DropdownMenuLabel,
} from "@/components/ui/dropdown-menu";
import {
  formatBytes,
  listCachedGguf,
  listCachedModels,
  listGgufVariants,
} from "@/features/hub";
import { formatParamCount } from "@/features/hub/lib/view-models";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import {
  IMAGE_CATALOG,
  catalogToModelOptions,
  curatedRowLabelFor,
} from "@/features/model-picker/components/model-selector/model-catalog";
import { useDenseQuantSchemes, useHostClass } from "@/hooks/use-host-class";
import {
  ChevronLeftStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { Settings01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  type ImageModelChoice,
  type ImageQuantRow,
  imageModelChoices,
  imageQuantRows,
  splitDownloaded,
} from "./create-image-mode";
import { loadedImageInfo } from "./create-image-ready";
import { CreateImageEject } from "./create-image-toggle";
import {
  type CreateImagePick,
  useCreateImageConfirmStore,
  useCreateImagePickerStore,
  useCreateImageStore,
} from "./stores/create-image-store";

const CHIP =
  "inline-flex h-[calc(18px*var(--ui-space-scale,1))] shrink-0 items-center whitespace-nowrap rounded-md";
const QUANT_CHIP = cn(
  CHIP,
  "bg-[rgb(0_0_0_/_calc(0.06*var(--contrast-wash-gain,1)))] px-1 font-mono text-ui-9 text-muted-foreground dark:bg-muted",
);
const FORMAT_DOT = {
  gguf: "bg-format-gguf",
  checkpoint: "bg-format-checkpoint",
} as const;

/** A heading in the panel's style that scrolls with the list: pinned, it sat over the rows under it. */
function PickerSection({ children }: { children: string }) {
  return (
    <DropdownMenuLabel
      className="plus-menu-section"
      style={{ position: "static" }}
    >
      {children}
    </DropdownMenuLabel>
  );
}

function OnDeviceDot() {
  return (
    <span
      aria-label="On device"
      title="On device"
      className="size-[calc(5px*var(--ui-space-scale,1))] shrink-0 rounded-full bg-status-success"
    />
  );
}

/** One row as the Images picker draws it: format dot, name, precision chips, then on-device mark and
 *  parameter count on the right; the description is its hover title. A GGUF row opens its
 *  quantizations below it instead of picking. */
function ImageModelRow({
  choice,
  downloaded,
  loaded,
  expanded,
  onToggle,
  onPick,
  quantCount,
}: {
  choice: ImageModelChoice;
  downloaded: boolean;
  loaded: boolean;
  expanded: boolean;
  onToggle: () => void;
  onPick: (pick: CreateImagePick) => void;
  /** Known once its listing arrives; the chevron shows only when there is a choice to make. */
  quantCount: number | null;
}) {
  const params = choice.totalParams
    ? formatParamCount(choice.totalParams)
    : null;
  const gguf = choice.kind === "gguf" && !choice.filename;
  return (
    <DropdownMenuItem
      className="create-image-row"
      // On hover only, as the Images picker shows it: in the row it took the name's room.
      title={choice.description}
      aria-expanded={gguf ? expanded : undefined}
      onSelect={(event) => {
        event.preventDefault();
        // The loaded model is picked as it is; any other GGUF opens its quantizations.
        if (gguf && !loaded) {
          onToggle();
          return;
        }
        onPick({
          repoId: choice.repoId,
          name: choice.name,
          kind: choice.kind,
          filename: choice.filename,
        });
      }}
    >
      <span
        className="flex size-[calc(10px*var(--ui-space-scale,1))] shrink-0 items-center justify-center"
        title={choice.format === "gguf" ? "GGUF" : "Safetensors"}
      >
        <span
          aria-hidden="true"
          className={cn(
            "size-[calc(5px*var(--ui-space-scale,1))] rounded-full",
            FORMAT_DOT[choice.format],
          )}
        />
      </span>
      <span className="flex min-w-0 flex-1 items-center gap-1.5">
        {/* On a narrow panel the name truncates rather than running under the columns. */}
        <span className="min-w-0 truncate">{choice.name}</span>
        {choice.tags.map((tag) => (
          <span key={tag} className={QUANT_CHIP}>
            {tag}
          </span>
        ))}
        {/* Inline after the name, where the Images picker puts its Loaded tag. */}
        {loaded ? <CreateImageEject /> : downloaded ? <OnDeviceDot /> : null}
      </span>
      {/* Two fixed columns, sized to the chip, so every parameter count lines up and the name keeps the rest. */}
      <span className="ml-auto flex shrink-0 items-center gap-1">
        <span className="flex w-[calc(42px*var(--ui-space-scale,1))] shrink-0 items-center justify-end">
          {params ? (
            <span
              className={cn(
                CHIP,
                "create-image-params border border-border px-1.5 text-ui-10 font-medium text-muted-foreground tabular-nums",
              )}
            >
              {params}
            </span>
          ) : null}
        </span>
        <span className="flex w-[calc(14px*var(--ui-space-scale,1))] shrink-0 items-center justify-center">
          {gguf && quantCount !== null && quantCount > 1 ? (
            <HugeiconsIcon
              // The submenu ">" drawn centred in its box (the menu's own sits at the box's right edge), so
              // turning it down for an open list keeps it in place.
              icon={ChevronRightStandardIcon}
              strokeWidth={1.75}
              className={cn(
                "size-[calc(14px*var(--ui-space-scale,1))] transition-transform",
                expanded && "rotate-90",
              )}
            />
          ) : null}
        </span>
      </span>
    </DropdownMenuItem>
  );
}

function QuantRow({
  choice,
  quant,
  onPick,
}: {
  choice: ImageModelChoice;
  quant: ImageQuantRow;
  onPick: (pick: CreateImagePick) => void;
}) {
  return (
    <DropdownMenuItem
      className="create-image-quant"
      onSelect={(event) => {
        event.preventDefault();
        onPick(quantPick(choice, quant));
      }}
    >
      {/* The format dot's slot, so the chip lines up under the model name. */}
      <span
        aria-hidden="true"
        className="w-[calc(10px*var(--ui-space-scale,1))] shrink-0"
      />
      <span className={QUANT_CHIP}>{quant.quant}</span>
      {quant.downloaded ? <OnDeviceDot /> : null}
      {quant.isDefault ? (
        <span className="plus-item-desc">Recommended</span>
      ) : null}
      {/* The model rows' columns: the size sits under the parameter counts. */}
      <span className="ml-auto flex shrink-0 items-center gap-1">
        <span className="w-[calc(42px*var(--ui-space-scale,1))] shrink-0 text-right font-mono text-ui-10 text-muted-foreground tabular-nums">
          {quant.sizeBytes > 0 ? formatBytes(quant.sizeBytes) : ""}
        </span>
        <span
          aria-hidden="true"
          className="w-[calc(14px*var(--ui-space-scale,1))] shrink-0"
        />
      </span>
    </DropdownMenuItem>
  );
}

type QuantListing =
  | { status: "loading" }
  | { status: "ready"; rows: ImageQuantRow[] }
  | { status: "error"; message: string };

// Per session: a repo's quantizations do not change while the app is open.
const quantCache = new Map<string, Promise<ImageQuantRow[]>>();

function readQuants(repoId: string): Promise<ImageQuantRow[]> {
  let rows = quantCache.get(repoId);
  if (!rows) {
    rows = listGgufVariants(repoId, hfApiToken(getHfToken()), {
      preferLocalCache: true,
    }).then((listing) =>
      imageQuantRows(listing?.variants ?? [], listing?.default_variant),
    );
    // A failed read is retried next time the picker opens.
    rows.catch(() => quantCache.delete(repoId));
    quantCache.set(repoId, rows);
  }
  return rows;
}

async function readDownloaded(): Promise<Set<string>> {
  const token = hfApiToken(getHfToken());
  const [models, ggufs] = await Promise.allSettled([
    listCachedModels(token),
    listCachedGguf(token),
  ]);
  const ids = new Set<string>();
  for (const result of [models, ggufs]) {
    if (result.status !== "fulfilled") continue;
    // A cancelled or unfinished download is not on device yet.
    for (const repo of result.value)
      if (!repo.partial) ids.add(repo.repo_id.toLowerCase());
  }
  return ids;
}

/** The + panel's body while Create image picks its image model, laid out like the Images page's
 *  picker. A pick asks to download (with the size) or load before anything starts. */
function quantPick(
  choice: ImageModelChoice,
  quant: ImageQuantRow,
): CreateImagePick {
  return {
    repoId: choice.repoId,
    name: choice.name,
    kind: "gguf",
    filename: quant.filename,
    quant: quant.quant,
  };
}

/** `onClose` closes the + panel. */
export function CreateImageModelPicker({ onClose }: { onClose: () => void }) {
  const host = useHostClass();
  const denseQuantSchemes = useDenseQuantSchemes();
  const navigate = useNavigate();
  const [downloaded, setDownloaded] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const [loaded, setLoaded] = useState<{
    repoId: string;
    filename: string | null;
  } | null>(null);
  const [expanded, setExpanded] = useState<string | null>(null);
  const [quants, setQuants] = useState<Record<string, QuantListing>>({});
  const choices = useMemo(() => {
    const offerable = new Set(
      catalogToModelOptions(IMAGE_CATALOG, host, denseQuantSchemes).map(
        (option) => option.id,
      ),
    );
    return imageModelChoices(IMAGE_CATALOG, offerable, (id) =>
      curatedRowLabelFor(id, IMAGE_CATALOG, host, denseQuantSchemes),
    );
  }, [host, denseQuantSchemes]);
  const isLoaded = (c: ImageModelChoice) =>
    loaded !== null && loaded.repoId.toLowerCase() === c.repoId.toLowerCase();
  const loadedChoice = choices.find(isLoaded) ?? null;
  // The loaded model heads the list on its own; the other sections leave it out.
  const { onDevice, recommended } = splitDownloaded(
    choices.filter((c) => !isLoaded(c)),
    downloaded,
  );

  useEffect(() => {
    let live = true;
    void readDownloaded().then((ids) => live && setDownloaded(ids));
    void loadedImageInfo().then((info) => live && setLoaded(info));
    return () => {
      live = false;
    };
  }, []);

  const mountedRef = useRef(true);
  useEffect(
    () => () => {
      mountedRef.current = false;
    },
    [],
  );

  // Closing the panel puts the menu back for next time.
  useEffect(
    () => () => useCreateImagePickerStore.getState().setOpen(false),
    [],
  );

  // The loaded model just turns Create image on; anything else asks to download, or loads at once when
  // it is already here. The question opens once the panel has gone, or the closing panel takes its focus.
  const onPick = (pick: CreateImagePick) => {
    const same =
      loaded !== null &&
      loaded.repoId.toLowerCase() === pick.repoId.toLowerCase() &&
      (!pick.filename || !loaded.filename || loaded.filename === pick.filename);
    if (same) {
      useCreateImageStore.getState().setEnabled(true);
    } else {
      afterPlusPanelCloses(() =>
        useCreateImageConfirmStore.getState().setPending(pick),
      );
    }
    onClose();
  };

  const onPickRef = useRef(onPick);
  onPickRef.current = onPick;
  // The GGUF row the user opened before its listing arrived: picked outright if it has one quant.
  const awaitingRef = useRef<ImageModelChoice | null>(null);

  // Every GGUF row's quantizations, read up front so a one-quant repo shows no chevron and picks at once.
  const ggufKey = choices
    .filter((c) => c.kind === "gguf" && !c.filename)
    .map((c) => c.repoId)
    .join("|");
  useEffect(() => {
    const repos = ggufKey ? ggufKey.split("|") : [];
    let next = 0;
    const settle = (repoId: string, listing: QuantListing) => {
      if (!mountedRef.current) return;
      setQuants((prev) => ({ ...prev, [repoId]: listing }));
      const waiting = awaitingRef.current;
      if (waiting?.repoId !== repoId || listing.status !== "ready") return;
      awaitingRef.current = null;
      if (listing.rows.length === 1)
        onPickRef.current(quantPick(waiting, listing.rows[0]));
    };
    // A few at a time: each uncached repo is a Hub listing.
    const worker = async () => {
      while (next < repos.length && mountedRef.current) {
        const repoId = repos[next++];
        try {
          settle(repoId, { status: "ready", rows: await readQuants(repoId) });
        } catch (error) {
          settle(repoId, {
            status: "error",
            message: error instanceof Error ? error.message : String(error),
          });
        }
      }
    };
    for (let i = 0; i < 4; i++) void worker();
  }, [ggufKey]);

  const toggle = (choice: ImageModelChoice) => {
    const repoId = choice.repoId;
    const next = expanded === repoId ? null : repoId;
    const known = quants[repoId];
    // A single quantization is picked straight away: there is nothing to choose between.
    if (next && known?.status === "ready" && known.rows.length === 1) {
      onPick(quantPick(choice, known.rows[0]));
      return;
    }
    awaitingRef.current = next && known?.status !== "ready" ? choice : null;
    setExpanded(next);
  };

  const rows = (list: ImageModelChoice[], onDeviceRows: boolean) =>
    list.map((choice) => {
      const open = expanded === choice.repoId;
      const listing = open ? quants[choice.repoId] : undefined;
      return [
        <ImageModelRow
          key={choice.repoId}
          choice={choice}
          downloaded={onDeviceRows}
          loaded={loaded?.repoId.toLowerCase() === choice.repoId.toLowerCase()}
          expanded={open}
          quantCount={(() => {
            const known = quants[choice.repoId];
            return known?.status === "ready" ? known.rows.length : null;
          })()}
          onToggle={() => toggle(choice)}
          onPick={onPick}
        />,
        open && (!listing || listing.status === "loading") ? (
          <div
            key={`${choice.repoId}:loading`}
            className="plus-menu-empty pl-[calc(28px*var(--ui-space-scale,1))]"
          >
            Reading quantizations…
          </div>
        ) : null,
        listing?.status === "error" ? (
          <div
            key={`${choice.repoId}:error`}
            className="plus-menu-empty pl-[calc(28px*var(--ui-space-scale,1))]"
          >
            Couldn't list quantizations: {listing.message}
          </div>
        ) : null,
        ...(listing?.status === "ready"
          ? listing.rows.map((quant) => (
              <QuantRow
                key={`${choice.repoId}:${quant.filename}`}
                choice={choice}
                quant={quant}
                onPick={onPick}
              />
            ))
          : []),
      ];
    });

  // Children of the panel itself, not a wrapper: the sticky headings paint the panel's background.
  return (
    <>
      <div
        className="plus-menu-empty flex items-center gap-1"
        data-create-image-picker=""
      >
        {/* Back to the + menu; the panel stays open. */}
        <button
          type="button"
          aria-label="Back to the menu"
          title="Back"
          onClick={() => useCreateImagePickerStore.getState().setOpen(false)}
          className="-my-1 -ml-1.5 flex size-[calc(24px*var(--ui-space-scale,1))] shrink-0 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-[rgb(0_0_0_/_calc(0.08*var(--contrast-wash-gain,1)))] hover:text-foreground dark:hover:bg-[rgb(255_255_255_/_calc(0.08*var(--contrast-wash-gain,1)))]"
        >
          <HugeiconsIcon
            icon={ChevronLeftStandardIcon}
            strokeWidth={1.75}
            className="size-[calc(14px*var(--ui-space-scale,1))]"
          />
        </button>
        Pick a model to create images:
      </div>
      {loadedChoice ? <PickerSection>Loaded</PickerSection> : null}
      {loadedChoice ? rows([loadedChoice], true) : null}
      {onDevice.length > 0 ? <PickerSection>On device</PickerSection> : null}
      {rows(onDevice, true)}
      <PickerSection>Recommended</PickerSection>
      {rows(recommended, false)}
      <DropdownMenuItem
        onSelect={() => {
          afterPlusPanelCloses(() => void navigate({ to: "/images" }));
        }}
      >
        <HugeiconsIcon icon={Settings01Icon} strokeWidth={2} />
        <PlusItemText
          label="Manage image models"
          description="On the Images page"
        />
      </DropdownMenuItem>
      <div
        className="plus-menu-footer flex flex-wrap items-center gap-x-3 gap-y-1"
        aria-hidden="true"
      >
        <span>
          <kbd className="plus-item-kbd">Esc</kbd> Close
        </span>
        <span>
          <kbd className="plus-item-kbd">↑↓</kbd> Select
        </span>
        <span>
          <kbd className="plus-item-kbd">Enter</kbd> Pick
        </span>
      </div>
    </>
  );
}
