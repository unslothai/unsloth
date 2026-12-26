// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { formatBytes } from "@/features/hub/lib/format";
import type { MediaScope, StarterEntry, StarterIcon } from "@/features/media-catalog/media-catalog";
import type { StarterCard, StarterOption } from "@/features/media-catalog/starter-choice";
import { useStarterCards } from "@/features/media-catalog/use-starter-cards";
import { useStarterSizes } from "@/features/media-catalog/use-starter-sizes";
import type { HostClass } from "@/features/model-picker/components/model-selector/host-artifact-policy";
import {
  Edit03Icon,
  FlashIcon,
  ImageIcon,
  Layers01Icon,
  SparklesIcon,
  TextFontIcon,
  Video01Icon,
  VolumeHighIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type ReactNode, useId } from "react";

const ICONS: Record<StarterIcon, IconSvgElement> = {
  fast: FlashIcon,
  quality: SparklesIcon,
  edit: Edit03Icon,
  text: TextFontIcon,
  combine: Layers01Icon,
  photo: ImageIcon,
  sound: VolumeHighIcon,
  video: Video01Icon,
};

function sizeLabel(option: StarterOption, planned: number | null | undefined): string {
  if (option.downloaded || planned === 0) return "Already downloaded";
  if (planned === undefined) return "Checking the download size…";
  const bytes = planned ?? option.downloadBytes;
  return bytes ? `About ${formatBytes(bytes)} to download` : "Needs a download";
}

function Card({
  card: { entry, option },
  planned,
  disabled,
  onStart,
}: {
  card: StarterCard;
  planned: number | null | undefined;
  disabled: boolean;
  onStart: (entry: StarterEntry, option: StarterOption) => void;
}) {
  const titleId = useId();
  const factsId = useId();
  return (
    <li
      aria-labelledby={titleId}
      data-testid={`starter-${entry.id}`}
      className="flex min-w-0 flex-col gap-3 rounded-xl border border-border/60 bg-card p-4 text-left text-card-foreground"
    >
      <div className="flex items-start gap-3">
        <span className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-muted text-muted-foreground">
          <HugeiconsIcon icon={ICONS[entry.icon] ?? SparklesIcon} className="size-4.5" strokeWidth={1.5} />
        </span>
        <div className="min-w-0 flex-1">
          <h3 id={titleId} className="text-sm font-medium leading-snug">
            {entry.title}
          </h3>
          <p className="mt-0.5 text-ui-12 leading-snug text-muted-foreground">{entry.description}</p>
        </div>
      </div>
      <p className="line-clamp-2 text-ui-12 leading-snug" title={entry.prompt}>
        <span className="text-muted-foreground">Try: </span>
        {entry.prompt}
      </p>
      <div className="mt-auto flex flex-wrap items-end justify-between gap-x-3 gap-y-2">
        <p id={factsId} className="min-w-0 flex-1 basis-40 text-ui-11 leading-snug text-muted-foreground">
          <span className="block truncate font-medium text-foreground" title={option.id}>
            {option.modelName}
          </span>
          <span className="block">{sizeLabel(option, planned)}</span>
          <span className="block">
            {option.usesSystemMemory ? "Runs here, using system memory too" : "Fits this computer"}
          </span>
        </p>
        <Button
          type="button"
          size="sm"
          variant="outline"
          className="text-ui-12"
          aria-describedby={`${titleId} ${factsId}`}
          disabled={disabled}
          onClick={() => onStart(entry, option)}
        >
          {option.downloaded || planned === 0 ? "Load" : "Set up"}
        </Button>
      </div>
    </li>
  );
}

export function StarterGallery({
  scope,
  host,
  onStart,
  disabled = false,
  fallback = null,
}: {
  scope: MediaScope;
  host: HostClass;
  onStart: (entry: StarterEntry, option: StarterOption) => void;
  disabled?: boolean;
  fallback?: ReactNode;
}) {
  const headingId = useId();
  const cards = useStarterCards(scope, host);
  const sizes = useStarterSizes(scope, cards);
  if (!cards.length) return fallback;
  return (
    // The stage centres its child, which would clip the top of a list taller than it.
    <section aria-labelledby={headingId} className="@container my-auto w-full max-w-4xl self-start">
      <h2 id={headingId} className="text-center text-base font-medium">
        {scope === "video" ? "What do you want to film?" : "What do you want to make?"}
      </h2>
      <p className="mt-1 text-center text-ui-12 text-muted-foreground">
        Pick one to set up the model and fill in an example. You see the download size first.
      </p>
      <ul className="mt-5 grid grid-cols-1 gap-3 @[36rem]:grid-cols-2 @[56rem]:grid-cols-3">
        {cards.map((card) => (
          <Card key={card.entry.id} card={card} planned={sizes[card.entry.id]} disabled={disabled} onStart={onStart} />
        ))}
      </ul>
    </section>
  );
}
