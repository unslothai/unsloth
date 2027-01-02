// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  afterPlusPanelCloses,
} from "@/components/assistant-ui/plus-menu-parts";
import {
  DropdownMenuItem,
  DropdownMenuLabel,
} from "@/components/ui/dropdown-menu";
import {
  formatDownloadBytes,
  listCachedGguf,
  listCachedModels,
  isHuggingFaceOffline,
  listGgufVariants,
} from "@/features/hub";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import { useImageCatalog } from "@/features/media-catalog/use-media-catalog";
import {
  catalogToModelOptions,
  curatedRowLabelFor,
  isSmallSharedGpu,
} from "@/features/model-picker/components/model-selector/model-catalog";
import { loadPickerGgufVariants } from "@/features/model-picker/components/model-selector/gguf-discovery";
import { useGpuInfo } from "@/hooks/use-gpu-info";
import { useMediaHost } from "@/hooks/use-host-class";
import { measuredSystemInfo } from "@/hooks/use-system";
import { useMediaLoadCards } from "@/hooks/use-media-load-cards";
import { cardForRow, gpuOnCard } from "@/lib/media-load-cards";
import {
  ChevronLeftStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { cn, formatCompact } from "@/lib/utils";
import {
  CheckmarkCircle02Icon,
  CloudIcon,
  Download01Icon,
  ImageIcon,
  Navigation05Icon,
} from "@hugeicons/core-free-icons";
import { ArrowRightIcon } from "lucide-react";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  type ImageModelChoice,
  type ImageQuantRow,
  deviceModelChoices,
  imageModelChoices,
  imageQuantRows,
  namesModel,
  quantPartsKey,
  splitDownloaded,
} from "./create-image-mode";
import { subscribeModelEjected } from "@/lib/model-lifecycle-events";
import { deviceImageModels, loadedImageInfo, turnOnCreateImage } from "./create-image-ready";
import { useImageQuantParts } from "./use-image-quant-sizes";
import { useConnectedImageModels } from "@/features/images/connected-models-api";
import { type ConnectedImageModel, connectedModelId, runNote } from "@/features/images/lib/connected-models";
import { isAccountOwner } from "@/features/auth/account-session";
import { ApiProviderLogo } from "./api-provider-logo";
import { CreateImageEject } from "./create-image-toggle";
import {
  type CreateImagePick,
  useCreateImageConfirmStore,
  useCreateImagePickerStore,
  generatorName,
  isConnectedGenerator,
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

function PickerSection({
  icon,
  children,
}: {
  icon: IconSvgElement;
  children: string;
}) {
  return (
    <DropdownMenuLabel
      className="plus-menu-section flex items-center gap-1.5"
      style={{ position: "static", paddingLeft: "calc(13px * var(--ui-space-scale, 1))", fontSize: "var(--plus-font)" }}
    >
      <HugeiconsIcon
        icon={icon}
        strokeWidth={1.75}
        className="size-[calc(14px*var(--ui-space-scale,1))] shrink-0"
      />
      {children}
    </DropdownMenuLabel>
  );
}

function OnDeviceDot() {
  return (
    <span
      aria-label="Model file on device. Additional files may be needed."
      title="Model file on device. Additional files may be needed."
      className="size-[calc(5px*var(--ui-space-scale,1))] shrink-0 rounded-full bg-status-success"
    />
  );
}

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
  quantCount: number | null;
}) {
  const params = choice.totalParams ? formatCompact(choice.totalParams) : null;
  const gguf = choice.kind === "gguf" && !choice.filename;
  const connectedPicked = useCreateImageStore((s) => s.enabled && isConnectedGenerator(s.generator));
  return (
    <DropdownMenuItem
      className="create-image-row"
      title={choice.description}
      aria-expanded={gguf ? expanded : undefined}
      onSelect={(event) => {
        event.preventDefault();
        if (gguf && !loaded) {
          onToggle();
          return;
        }
        onPick({
          repoId: choice.repoId,
          name: choice.name,
          kind: choice.kind,
          filename: choice.filename,
          displayRepoId: choice.displayRepoId,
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
        <span className="min-w-0 truncate">{choice.name}</span>
        {choice.tags.map((tag) => (
          <span key={tag} className={QUANT_CHIP}>
            {tag}
          </span>
        ))}
        {loaded && !connectedPicked ? <CreateImageEject /> : downloaded ? <OnDeviceDot /> : null}
      </span>
      <span className="ml-auto flex shrink-0 items-center gap-2">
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
              // Centred in its box, unlike the menu's own chevron, so rotating it keeps it in place.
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

function ConnectedModelRow({
  model,
  picked,
  onPick,
}: {
  model: ConnectedImageModel;
  picked: boolean;
  onPick: () => void;
}) {
  return (
    <DropdownMenuItem
      className="create-image-row"
      title={runNote(model)}
      onSelect={(event) => {
        event.preventDefault();
        onPick();
      }}
    >
      <span className="flex size-[calc(14px*var(--ui-space-scale,1))] shrink-0 items-center justify-center">
        <ApiProviderLogo providerType={model.provider_type} providerId={model.provider_id} className="size-full" />
      </span>
      <span className="flex min-w-0 flex-1 items-center gap-1.5">
        <span className="min-w-0 truncate">{model.label}</span>
        {picked ? <CreateImageEject /> : null}
      </span>
      <span className="plus-item-desc ml-auto shrink-0">{model.provider_name}</span>
    </DropdownMenuItem>
  );
}

function quantSizeTitle(quant: ImageQuantRow, partsBytes: number | undefined): string | undefined {
  if (quant.sizeBytes <= 0) return undefined;
  return partsBytes === undefined
    ? "This file only. The text encoder and VAE it needs can add more."
    : `${formatDownloadBytes(quant.sizeBytes)} model + ${formatDownloadBytes(partsBytes)} text encoder and VAE`;
}

function QuantRow({
  choice,
  quant,
  partsBytes,
  onPick,
}: {
  choice: ImageModelChoice;
  quant: ImageQuantRow;
  partsBytes: number | undefined;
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
      <span
        aria-hidden="true"
        className="w-[calc(10px*var(--ui-space-scale,1))] shrink-0"
      />
      <span className={QUANT_CHIP}>{quant.quant}</span>
      {quant.downloaded ? <OnDeviceDot /> : null}
      {quant.isDefault ? (
        <span className="plus-item-desc">Recommended</span>
      ) : null}
      <span className="ml-auto flex shrink-0 items-center gap-2">
        <span
          className="w-[calc(54px*var(--ui-space-scale,1))] shrink-0 pr-[calc(0.375rem+1px)] text-right font-mono text-ui-10 text-muted-foreground tabular-nums"
          title={quantSizeTitle(quant, partsBytes)}
        >
          {quant.sizeBytes > 0 ? formatDownloadBytes(quant.sizeBytes + (partsBytes ?? 0)) : ""}
        </span>
        <span
          aria-hidden="true"
          className="w-[calc(14px*var(--ui-space-scale,1))] shrink-0"
        />
      </span>
    </DropdownMenuItem>
  );
}

const NO_ROWS: ImageQuantRow[] = [];

type QuantListing =
  | { status: "loading" }
  // partial: the on-device quants, shown while the Hub's list is still on its way.
  | { status: "ready"; rows: ImageQuantRow[]; partial?: boolean }
  | { status: "error"; message: string };

// As the model picker reads a GGUF's quants: disk first when on device, then the Hub's.
function readQuants(
  repoId: string,
  onDevice: boolean,
  onCached: (rows: ImageQuantRow[]) => void,
): Promise<ImageQuantRow[]> {
  const rows = (listing: Awaited<ReturnType<typeof listGgufVariants>> | null | undefined) =>
    imageQuantRows(listing?.variants ?? [], listing?.default_variant);
  return loadPickerGgufVariants(
    (localOnly) => listGgufVariants(repoId, hfApiToken(getHfToken()), { localOnly }),
    { onDevice, canDiscoverRemote: () => !isHuggingFaceOffline() },
    (listing) => onCached(rows(listing)),
  ).then(rows);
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
    for (const repo of result.value)
      if (!repo.partial) ids.add(repo.repo_id.toLowerCase());
  }
  return ids;
}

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

export function CreateImageModelPicker({ onClose }: { onClose: () => void }) {
  const catalog = useImageCatalog();
  // Labels only, no sizes, so `open` stays false: it asks just where the cards run different formats.
  const card = cardForRow(useMediaLoadCards("image", { open: false, catalog: catalog }).answer);
  // The picker lives only while it is open.
  const { hostClass: host, denseQuantSchemes, slowRows, mediaOffers } = useMediaHost(card, true);
  // Nobody may have asked for this PC yet; the list keeps its order, its next opening knows it.
  useEffect(() => void measuredSystemInfo(), []);
  const smallSharedGpu = isSmallSharedGpu(gpuOnCard(useGpuInfo(), card));
  const navigate = useNavigate();
  const [downloaded, setDownloaded] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  // Quants are read once the picker knows which repos are on device.
  const [downloadedRead, setDownloadedRead] = useState(false);
  const [loaded, setLoaded] = useState<{
    repoId: string;
    filename: string | null;
  } | null>(null);
  // Runs on the owner's saved key, so only the owner's chat may use one.
  const owner = isAccountOwner();
  const listedModels = useConnectedImageModels(owner);
  const connectedModels = owner ? listedModels : [];
  const connectedPick = useCreateImageStore((s) => (s.enabled ? s.generator : null));
  const [expanded, setExpanded] = useState<string | null>(null);
  const [quants, setQuants] = useState<Record<string, QuantListing>>({});
  const [deviceModels, setDeviceModels] = useState<Awaited<ReturnType<typeof deviceImageModels>>>([]);
  const choices = useMemo(() => {
    const offerable = new Set(
      catalogToModelOptions(catalog, host, denseQuantSchemes, slowRows, mediaOffers).map(
        (option) => option.id,
      ),
    );
    return [
      ...deviceModelChoices(deviceModels, catalog),
      ...imageModelChoices(
        catalog,
        offerable,
        (id) => curatedRowLabelFor(id, catalog, host, denseQuantSchemes, slowRows, mediaOffers),
        host,
        smallSharedGpu,
        mediaOffers,
      ),
    ];
  }, [catalog, host, smallSharedGpu, denseQuantSchemes, slowRows, mediaOffers, deviceModels]);
  const isLoaded = (c: ImageModelChoice) => loaded !== null && (c.localLoaded ?? namesModel(c, loaded));
  const loadedChoice = choices.find(isLoaded) ?? null;
  const { onDevice, recommended } = splitDownloaded(
    choices.filter((c) => !isLoaded(c)),
    downloaded,
    deviceModels,
  );

  useEffect(() => {
    let live = true;
    void readDownloaded().then((ids) => {
      if (!live) return;
      setDownloaded(ids);
      setDownloadedRead(true);
    });
    void loadedImageInfo().then((info) => live && setLoaded(info));
    void deviceImageModels().then((models) => live && setDeviceModels(models));
    // Eject keeps the picker open, so picking that row again must load it.
    const unsubscribe = subscribeModelEjected("image", () => live && setLoaded(null));
    return () => {
      live = false;
      unsubscribe();
    };
  }, []);

  // The + menu's scroll carries over, and on-device rows that land above it would stay out of view.
  const topRef = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const viewport = topRef.current?.closest('[data-slot="dropdown-menu-viewport"]');
    if (viewport) viewport.scrollTop = 0;
  }, []);

  // StrictMode replays this cleanup on mount: setup sets it back, and only a real unmount closes the picker.
  const alive = useRef(false);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
      queueMicrotask(() => {
        if (!alive.current) useCreateImagePickerStore.getState().setOpen(false);
      });
    };
  }, []);

  const onPick = (pick: CreateImagePick) => {
    const rows = choices.filter((c) => c.repoId === pick.repoId);
    const local = rows.find((c) => c.localLoaded !== undefined && c.filename === pick.filename);
    const same =
      loaded !== null &&
      (local?.localLoaded ??
        (rows.some((c) => namesModel(c, loaded)) &&
          (!pick.filename || !loaded.filename || loaded.filename === pick.filename)));
    if (same) {
      useCreateImageConfirmStore.setState({ latest: pick });
      useCreateImageStore.getState().setGenerator(generatorName(loaded.repoId, pick.filename ?? loaded.filename));
      turnOnCreateImage();
    } else {
      // Opened at once, the closing panel would take the dialog's focus.
      afterPlusPanelCloses(() =>
        useCreateImageConfirmStore.getState().setPending({ ...pick, replacingImage: loaded !== null }),
      );
    }
    onClose();
  };

  const onPickRef = useRef(onPick);
  onPickRef.current = onPick;
  const awaitingRef = useRef<ImageModelChoice | null>(null);

  const ggufKey = choices
    .filter((c) => c.kind === "gguf" && !c.filename)
    .map((c) => c.repoId)
    .join("|");
  useEffect(() => {
    if (!downloadedRead) return;
    const repos = ggufKey ? ggufKey.split("|") : [];
    let next = 0;
    const settle = (repoId: string, listing: QuantListing) => {
      if (!alive.current) return;
      setQuants((prev) => ({ ...prev, [repoId]: listing }));
      const waiting = awaitingRef.current;
      if (waiting?.repoId !== repoId || listing.status !== "ready" || listing.partial) return;
      awaitingRef.current = null;
      if (listing.rows.length === 1)
        onPickRef.current(quantPick(waiting, listing.rows[0]));
    };
    const worker = async () => {
      while (next < repos.length && alive.current) {
        const repoId = repos[next++];
        try {
          const onDevice = downloaded.has(repoId.toLowerCase());
          const cached = (rows: ImageQuantRow[]) =>
            settle(repoId, { status: "ready", rows, partial: true });
          settle(repoId, { status: "ready", rows: await readQuants(repoId, onDevice, cached) });
        } catch (error) {
          settle(repoId, {
            status: "error",
            message: error instanceof Error ? error.message : String(error),
          });
        }
      }
    };
    for (let i = 0; i < 4; i++) void worker();
  }, [ggufKey, downloadedRead, downloaded]);

  const toggle = (choice: ImageModelChoice) => {
    const repoId = choice.repoId;
    const next = expanded === repoId ? null : repoId;
    const known = quants[repoId];
    const final = known?.status === "ready" && !known.partial;
    if (next && final && known.rows.length === 1) {
      onPick(quantPick(choice, known.rows[0]));
      return;
    }
    awaitingRef.current = next && !final ? choice : null;
    setExpanded(next);
  };

  const openListing = expanded ? quants[expanded] : undefined;
  const quantParts = useImageQuantParts(expanded, openListing?.status === "ready" ? openListing.rows : NO_ROWS);

  const rows = (list: ImageModelChoice[], onDeviceRows: boolean) =>
    list.map((choice) => {
      const open = expanded === choice.repoId;
      const listing = open ? quants[choice.repoId] : undefined;
      return [
        <ImageModelRow
          key={generatorName(choice.repoId, choice.filename)}
          choice={choice}
          downloaded={onDeviceRows}
          loaded={isLoaded(choice)}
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
                partsBytes={quantParts.get(quantPartsKey(quant))}
                onPick={onPick}
              />
            ))
          : []),
      ];
    });

  // Children of the panel, not a wrapper: the headings take the panel's background.
  return (
    <>
      <div ref={topRef} className="create-image-top-fade" aria-hidden="true" />
      <div
        className="plus-menu-empty flex items-center gap-1"
        data-create-image-picker=""
      >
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
        <span className="text-[calc(var(--plus-font)-1px*var(--plus-s))]">
          Pick a model to create images
        </span>
        {/* A menu item so the arrow keys reach it. */}
        <DropdownMenuItem
          title="Open the Images page"
          onSelect={() =>
            afterPlusPanelCloses(() => void navigate({ to: "/images" }))
          }
          className="create-image-open-page"
        >
          <HugeiconsIcon icon={ImageIcon} strokeWidth={1.75} />
          Images
          <ArrowRightIcon strokeWidth={1.75} />
        </DropdownMenuItem>
      </div>
      {loadedChoice ? <PickerSection icon={CheckmarkCircle02Icon}>Loaded</PickerSection> : null}
      {loadedChoice ? rows([loadedChoice], true) : null}
      {onDevice.length > 0 ? <PickerSection icon={Download01Icon}>Image models on device</PickerSection> : null}
      {rows(onDevice, true)}
      {connectedModels.length > 0 ? <PickerSection icon={CloudIcon}>Connected</PickerSection> : null}
      {connectedModels.map((model) => {
        const id = connectedModelId(model);
        return (
          <ConnectedModelRow
            key={id}
            model={model}
            picked={connectedPick === id}
            onPick={() => {
              useCreateImageStore.getState().setGenerator(id, model.label);
              turnOnCreateImage();
              onClose();
            }}
          />
        );
      })}
      <PickerSection icon={Navigation05Icon}>Discover models</PickerSection>
      {rows(recommended, false)}
      <div className="plus-menu-dock" />
      <div className="create-image-hints" aria-hidden="true">
        {[
          ["↑↓", "navigate"],
          ["↵", "pick"],
          ["esc", "close"],
        ].map(([key, action]) => (
          <span key={key}>
            <kbd>{key}</kbd>
            {action}
          </span>
        ))}
      </div>
    </>
  );
}
