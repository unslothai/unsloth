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
  if (option.downloaded || planned === 0) return "Downloaded";
  if (planned === undefined) return "Checking the download size…";
  const bytes = planned ?? option.downloadBytes;
  return bytes ? `${formatBytes(bytes)} download` : "Needs a download";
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
      className="group/starter relative flex min-w-0 flex-col gap-4 rounded-2xl bg-wash-5 p-4 text-left transition-colors hover:bg-wash-8"
    >
      <span className="flex size-10 shrink-0 items-center justify-center rounded-full bg-wash-8 text-foreground">
        <HugeiconsIcon icon={ICONS[entry.icon] ?? SparklesIcon} className="size-5" strokeWidth={1.5} />
      </span>
      <div className="min-w-0 flex-1">
        <h3 id={titleId} className="text-ui-15 font-medium leading-snug">
          {entry.title}
        </h3>
        <p className="mt-1 text-pretty text-ui-13 leading-snug text-muted-foreground">{entry.description}</p>
      </div>
      <div className="flex items-center justify-between gap-3">
        <p id={factsId} className="min-w-0 flex-1 text-ui-12 leading-snug text-muted-foreground">
          <span className="block truncate font-medium text-foreground" title={option.id}>
            {option.modelName}
          </span>
          <span className="block">
            {sizeLabel(option, planned)}
            {option.usesSystemMemory ? ", uses system memory too" : ""}
          </span>
        </p>
        <Button
          type="button"
          size="sm"
          variant="outline"
          className="text-ui-13 after:absolute after:inset-0 after:rounded-2xl group-hover/starter:bg-foreground group-hover/starter:text-background dark:group-hover/starter:bg-foreground"
          title={`Try: ${entry.prompt}`}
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
    <section aria-labelledby={headingId} className="@container w-full max-w-4xl">
      <p id={headingId} className="text-center text-ui-13 text-muted-foreground">
        Each one sets up a model and fills in an example to try.
      </p>
      <ul className="mt-5 flex flex-wrap justify-center gap-3 text-left [&>*]:w-full @[36rem]:[&>*]:w-[calc(50%-0.375rem)] @[56rem]:[&>*]:w-[calc((100%-1.5rem)/3)]">
        {cards.map((card) => (
          <Card key={card.entry.id} card={card} planned={sizes[card.entry.id]} disabled={disabled} onStart={onStart} />
        ))}
      </ul>
    </section>
  );
}
