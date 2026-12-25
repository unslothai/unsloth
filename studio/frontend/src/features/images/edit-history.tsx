// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useMemo, useState } from "react";

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

import { fetchGalleryObjectUrl, galleryThumbnailUrl, type GalleryImage } from "./api";
import { listImageVersions } from "./image-sources-api";
import { hasVersions, versionPath } from "./lib/edit-history";
import { recipeWorkflowLabel } from "./workflows";

function VersionThumb({ image, src }: { image: GalleryImage; src?: string }) {
  const [own, setOwn] = useState<string | null>(null);
  const missing = src === undefined;
  useEffect(() => {
    if (!missing) return;
    let url: string | null = null;
    let current = true;
    fetchGalleryObjectUrl(galleryThumbnailUrl(image.url))
      .then((got) => {
        url = got.url;
        if (current) setOwn(got.url);
        else URL.revokeObjectURL(got.url);
      })
      .catch(() => undefined);
    return () => {
      current = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [image.url, missing]);
  const shown = src ?? own;
  return shown ? <img src={shown} alt="" draggable={false} className="size-full object-cover" /> : null;
}

export function EditHistory({
  image,
  images,
  thumbs,
  onPick,
}: {
  image: GalleryImage;
  images: readonly GalleryImage[];
  thumbs: Readonly<Record<string, string>>;
  onPick: (image: GalleryImage) => void;
}) {
  const related = hasVersions(image, images);
  const signature = useMemo(
    () => images.filter((i) => i.sources?.init?.id).map((i) => i.id).join("|"),
    [images],
  );
  const [versions, setVersions] = useState<GalleryImage[]>([]);
  useEffect(() => {
    if (!related) {
      // The rest of the chain may not be loaded in the strip, so a tree already read here stays.
      setVersions((prev) => (prev.some((v) => v.id === image.id) ? prev : []));
      return;
    }
    const request = new AbortController();
    listImageVersions(image.id, request.signal)
      .then(setVersions)
      .catch(() => undefined);
    return () => request.abort();
  }, [image.id, related, signature]);

  if (versions.length < 2 || !versions.some((v) => v.id === image.id)) return null;
  const path = versionPath(versions, image.id);
  return (
    <div
      data-testid="images-edit-history"
      role="group"
      aria-label="Edit history"
      className="hover-scrollbar absolute left-4 top-2 z-10 flex max-w-[calc(100%-2rem)] items-center @[50rem]:max-w-[calc(100%-26rem)] gap-1.5 overflow-x-auto rounded-2xl bg-background/80 p-1.5 shadow-lg ring-1 ring-border backdrop-blur"
    >
      {versions.map((version, index) => {
        const label = index === 0 ? "Original" : recipeWorkflowLabel(version.workflow);
        return (
          <Tooltip key={version.id}>
            <TooltipTrigger asChild={true}>
              <button
                type="button"
                aria-label={`${label}: ${version.prompt}`}
                aria-current={version.id === image.id || undefined}
                onClick={() => onPick(version)}
                className={cn(
                  "size-10 shrink-0 overflow-hidden rounded-lg bg-muted outline-none transition-opacity focus-visible:ring-2 focus-visible:ring-ring",
                  version.id === image.id && "ring-2 ring-foreground",
                  !path.has(version.id) && "opacity-50 hover:opacity-100",
                )}
              >
                <VersionThumb image={version} src={thumbs[version.id]} />
              </button>
            </TooltipTrigger>
            <TooltipContent side="bottom" className="max-w-64">
              <span className="block font-medium">{label}</span>
              <span className="line-clamp-3">{version.prompt}</span>
            </TooltipContent>
          </Tooltip>
        );
      })}
    </div>
  );
}
