// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { InfoHint } from "@/components/ui/info-hint";
import { formatBytes } from "@/features/hub/lib/format";
import type { MediaScope, StarterEntry, StarterIcon } from "@/features/media-catalog/media-catalog";
import type { StarterCard, StarterOption } from "@/features/media-catalog/starter-choice";
import { useImageModelOnDevice } from "@/features/media-catalog/use-image-model-on-device";
import { useStarterCards } from "@/features/media-catalog/use-starter-cards";
import { useStarterSizes } from "@/features/media-catalog/use-starter-sizes";
import type { HostClass } from "@/features/model-picker/components/model-selector/host-artifact-policy";
import { cn } from "@/lib/utils";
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

const PINK = ["#edc4f1", "#e8aae2"] as const;
const BLUE = ["#9ad5fb", "#86b8f9"] as const;
const GREEN = ["#a8e4c9", "#8fdcbc"] as const;
const GLOW: Record<StarterIcon, readonly [string, string]> = {
  photo: GREEN,
  quality: BLUE,
  combine: PINK,
  fast: PINK,
  edit: PINK,
  text: BLUE,
  sound: [PINK[1], BLUE[1]],
  video: PINK,
};

function sizeLabel(option: StarterOption, planned: number | null | undefined): string {
  if (option.downloaded || planned === 0) return "Downloaded";
  if (planned === undefined) return "Checking size…";
  const bytes = planned ?? option.downloadBytes;
  return bytes ? formatBytes(bytes) : "Needs a download";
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
  const hints = [entry.note, option.usesSystemMemory && "Uses system memory too."].filter(Boolean);
  const [one, two] = GLOW[entry.icon] ?? GLOW.quality;
  const here = option.downloaded || planned === 0;
  return (
    <li
      aria-labelledby={titleId}
      data-testid={`starter-${entry.id}`}
      className="group/starter relative flex min-h-48 min-w-0 flex-col overflow-hidden rounded-[26px] bg-card p-5 text-left shadow-[var(--composer-shadow)] transition-transform duration-200 hover:-translate-y-0.5 motion-reduce:transform-none"
    >
      <span
        aria-hidden={true}
        className="absolute -right-8 -top-14 size-44 rounded-full opacity-75 blur-2xl transition-opacity duration-300 group-hover/starter:opacity-100 dark:opacity-35 dark:group-hover/starter:opacity-55"
        style={{ background: `linear-gradient(140deg, ${one}, ${two})` }}
      />
      <HugeiconsIcon
        icon={ICONS[entry.icon] ?? SparklesIcon}
        className="absolute right-5 top-5 size-7"
        strokeWidth={1.6}
      />
      <div className="relative mt-auto pt-10">
        <h3
          id={titleId}
          className="text-balance font-heading text-ui-18 font-medium leading-tight tracking-[-0.01em]"
        >
          {entry.title}
        </h3>
        <p className="mt-1 text-pretty text-ui-14 leading-snug text-muted-foreground">{entry.description}</p>
      </div>
      <div className="relative mt-4 flex items-center justify-between gap-3">
        <div id={factsId} className="min-w-0 flex-1 text-ui-12 leading-snug text-muted-foreground">
          <span className="block truncate font-medium text-foreground/80" title={option.id}>
            {option.modelName}
          </span>
          <span className="flex items-center gap-1 tabular-nums">
            {sizeLabel(option, planned)}
            {hints.length > 0 && (
              <span className="relative z-10 flex shrink-0 [&_[data-slot=info-hint]]:pointer-events-auto! [&_[data-slot=info-hint]]:opacity-100!">
                <InfoHint>{hints.join(" ")}</InfoHint>
              </span>
            )}
          </span>
        </div>
        <button
          type="button"
          className="flex h-9 shrink-0 cursor-pointer items-center rounded-full bg-foreground px-4 text-ui-13 font-medium text-background outline-none transition-opacity hover:opacity-88 focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-card disabled:cursor-default disabled:opacity-40"
          aria-describedby={`${titleId} ${factsId}`}
          disabled={disabled}
          onClick={() => onStart(entry, option)}
        >
          {here ? "Load" : "Set up"}
          <span aria-hidden={true} className="absolute -inset-x-5 -bottom-5 -top-60" />
        </button>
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
  const hasImageModel = useImageModelOnDevice(scope === "image");
  if (!cards.length || (scope === "image" && hasImageModel !== false)) return fallback;
  return (
    <section aria-labelledby={headingId} className="@container w-full max-w-4xl">
      <p id={headingId} className="text-center text-ui-14 text-muted-foreground">
        Each one sets up a model and fills in an example to try.
      </p>
      <ul
        className={cn(
          "mt-6 flex flex-wrap justify-center gap-3 text-left [&>*]:w-full @[36rem]:[&>*]:w-[calc(50%-0.375rem)] @[56rem]:[&>*]:w-[calc((100%-1.5rem)/3)]",
          cards.length === 3 && "@[40rem]:[&>*]:w-[calc((100%-1.5rem)/3)]",
        )}
      >
        {cards.map((card) => (
          <Card key={card.entry.id} card={card} planned={sizes[card.entry.id]} disabled={disabled} onStart={onStart} />
        ))}
      </ul>
    </section>
  );
}
